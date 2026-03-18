Place a trained ONNX maze policy here as:

public/models/maze-agent.onnx

Expected inputs:
- local_input  -> [1, 3, 5, 5]
- global_input -> [1, 2, H, W]
- scalar_input -> [1, 7]

Expected output names supported by the app:
- action_logits
- policy
- output

The app falls back to a simple valid-move prior if the model is missing or incompatible.
