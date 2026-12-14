# keystone-perception

Stateless single-event visual perception for security cameras, extracted from
[Keystone](https://github.com/seeARMS/keystone). Licensed under Apache-2.0.

It aligns frames, picks time-aligned detail crops, rejects translucent
reflections, prompts a vision-language model and grounds its answer (vehicle
makes, wildlife species), and returns one canonical `PerceptionResult`.

The core needs only Pillow, NumPy and aiohttp. Heavy models plug in through
adapters (`ObjectDetector`, `MultimodalEmbedder`, `VisionTransport`); the
`[onnx]` extra adds ONNX Runtime for hosts that run YOLOX or CLIP locally.

```python
from keystone_perception import FrameInput, PerceptionRequest, VisionConfig, analyze_event
from keystone_perception.vlm import VisionClient

client = VisionClient(VisionConfig(provider="ollama", model="qwen3.5:9b"))
result = await analyze_event(
    PerceptionRequest(frames=(FrameInput(id="f1", timestamp_ms=0, image_bytes=jpeg),)),
    vision_client=client,
)
print(result.to_dict())
```
