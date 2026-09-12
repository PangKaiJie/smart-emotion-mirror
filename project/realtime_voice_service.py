"""Qwen3.5 Omni Realtime voice session.

This module owns the long-lived microphone/WebSocket/audio-output lifecycle so
the UI and local business logic do not need to know about DashScope events.
"""

import base64
import os
import queue
import threading
import time
from typing import Callable, Optional

try:
    from dashscope.audio.qwen_omni import OmniRealtimeCallback as _OmniRealtimeCallback
except ImportError:
    class _OmniRealtimeCallback:
        """Import-time fallback; the real SDK is checked when start() runs."""
        pass


class _PcmOutput:
    """Non-blocking PCM speaker queue that can be flushed on interruption."""

    def __init__(self, pyaudio_instance, sample_format, sample_rate: int = 24000):
        self._pyaudio = pyaudio_instance
        self._sample_format = sample_format
        self._sample_rate = sample_rate
        self._queue: queue.Queue = queue.Queue(maxsize=80)
        self._stop = threading.Event()
        self._clear = threading.Event()
        self._stream = None
        self._thread = None

    def start(self):
        self._stream = self._pyaudio.open(
            format=self._sample_format,
            channels=1,
            rate=self._sample_rate,
            output=True,
            frames_per_buffer=3200,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def add(self, data: bytes):
        if self._stop.is_set():
            return
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            # Dropping the oldest packet is preferable to accumulating seconds
            # of stale speech when the user interrupts the assistant.
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(data)
            except queue.Empty:
                pass

    def clear(self):
        self._clear.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _run(self):
        while not self._stop.is_set():
            try:
                data = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._clear.is_set():
                self._clear.clear()
                continue
            try:
                if self._stream:
                    self._stream.write(data)
            except Exception as exc:
                print(f"实时语音播放失败: {exc}")

    def close(self):
        self._stop.set()
        self.clear()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


class _RealtimeCallback(_OmniRealtimeCallback):
    def __init__(self, service):
        self.service = service

    def on_open(self):
        print("实时语音连接已建立")
        self.service._connected.set()

    def on_close(self, close_status_code, close_msg):
        print(f"实时语音连接已关闭: code={close_status_code}, msg={close_msg}")
        self.service._running.clear()

    def on_event(self, response: dict):
        try:
            event_type = response.get("type", "")

            if event_type == "response.audio.delta":
                self.service._output.add(base64.b64decode(response.get("delta", "")))
            elif event_type == "input_audio_buffer.speech_started":
                # Server VAD supports interruption. Flush audio that has not
                # reached the sound device yet so old speech is not heard.
                self.service._output.clear()
            elif event_type == "conversation.item.input_audio_transcription.completed":
                text = response.get("transcript", "").strip()
                if text:
                    print(f"[用户] {text}")
                    instructions = self.service._on_user_text(text)
                    if instructions:
                        self.service.respond_with_instructions(instructions)
                    else:
                        self.service.create_response()
            elif event_type == "response.audio_transcript.done":
                # With audio output enabled, response.text.done may also be
                # emitted. Handle only the audio transcript to avoid duplicates.
                text = response.get("transcript", "").strip()
                if text:
                    print(f"[小芊] {text}")
                    self.service._on_assistant_text(text)
            elif event_type == "error":
                print(f"实时模型错误: {response}")
        except Exception as exc:
            print(f"处理实时模型事件失败: {exc}")


class RealtimeVoiceService:
    """Long-lived Qwen3.5-Omni-Flash-Realtime session."""

    def __init__(
        self,
        api_key: str,
        url: Optional[str] = None,
        model: str = "qwen3.5-omni-flash-realtime",
        voice: str = "Ethan",
        instructions: str = "",
        on_user_text: Optional[Callable[[str], None]] = None,
        on_assistant_text: Optional[Callable[[str], None]] = None,
    ):
        self.api_key = api_key
        self.url = url or os.getenv(
            "DASHSCOPE_REALTIME_URL",
            "wss://llm-bjup29tr8seuz9ue.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime",
        )
        self.model = model
        self.voice = voice
        self.instructions = instructions
        self._on_user_text = on_user_text or (lambda _text: None)
        self._on_assistant_text = on_assistant_text or (lambda _text: None)

        self._running = threading.Event()
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._pyaudio = None
        self._mic = None
        self._reader_thread = None
        self._conversation = None
        self._output = None
        self._start_lock = threading.Lock()
        self._speech_active = False
        self._silence_chunks = 0
        self._vad_threshold = int(os.getenv("SMART_MIRROR_VAD_THRESHOLD", "120"))
        self._silence_limit = 7
        self._mic_rate = 16000
        self._mic_chunk_size = 3200

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def is_listening(self) -> bool:
        return self.is_running and not self._stop.is_set()

    def start(self):
        with self._start_lock:
            if self.is_running:
                return

            try:
                import dashscope
                import pyaudio
                from dashscope.audio.qwen_omni import (
                    AudioFormat,
                    MultiModality,
                    OmniRealtimeConversation,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "实时语音依赖未安装，请执行 pip install -r project/requirements.txt"
                ) from exc

            dashscope.api_key = self.api_key
            self._pyaudio = pyaudio.PyAudio()
            self._output = _PcmOutput(
                self._pyaudio,
                sample_format=pyaudio.paInt16,
                sample_rate=24000,
            )
            self._output.start()

            callback = _RealtimeCallback(self)

            self._conversation = OmniRealtimeConversation(
                model=self.model,
                callback=callback,
                url=self.url,
            )
            self._stop.clear()
            self._connected.clear()
            self._conversation.connect()
            self._connected.wait(timeout=5)
            self._conversation.update_session(
                output_modalities=[MultiModality.AUDIO, MultiModality.TEXT],
                voice=self.voice,
                input_audio_format=AudioFormat.PCM_16000HZ_MONO_16BIT,
                output_audio_format=AudioFormat.PCM_24000HZ_MONO_16BIT,
                enable_input_audio_transcription=True,
                # Local VAD gives the application one authoritative turn
                # boundary. Server-side VAD would auto-generate a response
                # before local command execution can finish.
                enable_turn_detection=False,
                instructions=self.instructions,
            )

            self._open_microphone(pyaudio)
            self._running.set()
            self._reader_thread = threading.Thread(target=self._read_microphone, daemon=True)
            self._reader_thread.start()
            print("实时语音对话已启动，请直接说话")

    def _open_microphone(self, pyaudio_module):
        """Open the default input device, resampling if 16 kHz is unsupported."""
        requested_device = os.getenv("SMART_MIRROR_INPUT_DEVICE")
        device_index = int(requested_device) if requested_device else None
        common = {
            "format": pyaudio_module.paInt16,
            "channels": 1,
            "input": True,
        }
        if device_index is None:
            selected_info = self._pyaudio.get_default_input_device_info()
            selected_label = "系统默认"
        else:
            selected_info = self._pyaudio.get_device_info_by_index(device_index)
            selected_label = f"手动指定 {device_index}"
        print(
            f"实时麦克风设备: {selected_label} / {selected_info.get('name')} / "
            f"输入通道 {selected_info.get('maxInputChannels')} / "
            f"默认采样率 {selected_info.get('defaultSampleRate')}"
        )
        try:
            self._mic = self._pyaudio.open(
                **common,
                rate=16000,
                frames_per_buffer=3200,
                input_device_index=device_index,
            )
            self._mic_rate = 16000
            self._mic_chunk_size = 3200
            print("麦克风已打开: 16000 Hz PCM")
            return
        except Exception as first_error:
            if device_index is None:
                device_info = self._pyaudio.get_default_input_device_info()
                native_rate = int(device_info.get("defaultSampleRate", 44100))
            else:
                device_info = self._pyaudio.get_device_info_by_index(device_index)
                native_rate = int(device_info.get("defaultSampleRate", 44100))
            if native_rate == 16000:
                raise

            print(
                f"麦克风不支持 16000 Hz，改用设备原生采样率 {native_rate} Hz并转换: {first_error}"
            )
            self._mic = self._pyaudio.open(
                **common,
                rate=native_rate,
                frames_per_buffer=max(1, round(native_rate * 0.1)),
                input_device_index=device_index,
            )
            self._mic_rate = native_rate
            self._mic_chunk_size = max(1, round(native_rate * 0.1))

    @staticmethod
    def _resample_to_16k(data: bytes, source_rate: int) -> bytes:
        if source_rate == 16000:
            return data
        import numpy as np
        samples = np.frombuffer(data, dtype=np.int16)
        if samples.size < 2:
            return data
        target_size = max(1, round(samples.size * 16000 / source_rate))
        source_x = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        target_x = np.linspace(0.0, 1.0, target_size, endpoint=False)
        converted = np.interp(target_x, source_x, samples).astype(np.int16)
        return converted.tobytes()

    def _read_microphone(self):
        while not self._stop.is_set():
            try:
                data = self._mic.read(
                    self._mic_chunk_size,
                    exception_on_overflow=False,
                )
                data = self._resample_to_16k(data, self._mic_rate)
                import numpy as np
                samples = np.frombuffer(data, dtype=np.int16)
                level = int(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0
                is_voice = level >= self._vad_threshold

                if is_voice and not self._speech_active:
                    self._speech_active = True
                    self._silence_chunks = 0
                    if self._conversation:
                        self._conversation.clear_appended_audio()
                if self._speech_active and self._conversation:
                    self._conversation.append_audio(base64.b64encode(data).decode("ascii"))

                if self._speech_active:
                    if is_voice:
                        self._silence_chunks = 0
                    else:
                        self._silence_chunks += 1
                        if self._silence_chunks >= self._silence_limit:
                            self._speech_active = False
                            self._silence_chunks = 0
                            self._conversation.commit()
            except Exception as exc:
                if not self._stop.is_set():
                    print(f"实时麦克风读取失败: {exc}")
                break

    def respond_with_instructions(self, instructions: str):
        """Ask the current realtime session to speak a local result."""
        if not self._conversation or not self.is_running:
            return
        try:
            self._conversation.create_response(instructions=instructions)
        except Exception as exc:
            print(f"实时结果播报失败: {exc}")

    def create_response(self):
        if self._conversation and self.is_running:
            try:
                self._conversation.create_response()
            except Exception as exc:
                print(f"实时回复生成失败: {exc}")

    def stop(self):
        with self._start_lock:
            self._stop.set()
            self._running.clear()
            if self._reader_thread:
                self._reader_thread.join(timeout=1.0)
            if self._mic:
                try:
                    self._mic.stop_stream()
                    self._mic.close()
                except Exception:
                    pass
                self._mic = None
            if self._conversation:
                try:
                    self._conversation.close()
                except Exception:
                    pass
                self._conversation = None
            if self._output:
                self._output.close()
                self._output = None
            if self._pyaudio:
                self._pyaudio.terminate()
                self._pyaudio = None
