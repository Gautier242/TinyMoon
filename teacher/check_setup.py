import argparse
import hashlib
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
WEIGHTS = PROJECT / 'dinov3/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'


def validate_cuda():
    import torch
    import torchvision

    print(f'PyTorch {torch.__version__}, Torchvision {torchvision.__version__}, CUDA {torch.version.cuda}')
    if not torch.cuda.is_available():
        raise SystemExit('Step 1 failed. CUDA is unavailable in this process.')
    device = torch.device('cuda:0')
    print(f'GPU {torch.cuda.get_device_name(device)}, capability {torch.cuda.get_device_capability(device)}')
    print(f'Compiled architectures {torch.cuda.get_arch_list()}')

    matrix = torch.ones((256, 256), device=device)
    torch.testing.assert_close(matrix @ matrix, torch.full_like(matrix, 256))
    boxes = torch.tensor([[0., 0., 10., 10.], [20., 20., 30., 30.]], device=device)
    scores = torch.tensor([.9, .8], device=device)
    assert torchvision.ops.nms(boxes, scores, .5).tolist() == [0, 1]

    torch.manual_seed(42)
    image = torch.randn(1, 3, 32, 32, device=device, requires_grad=True)
    filters = torch.randn(8, 3, 3, 3, device=device, requires_grad=True)
    loss = torch.nn.functional.conv2d(image, filters).square().mean()
    loss.backward()
    torch.cuda.synchronize(device)
    for tensor in (image, filters):
        assert tensor.grad is not None and tensor.grad.is_cuda
        assert torch.isfinite(tensor.grad).all().item()
        assert torch.count_nonzero(tensor.grad).item() > 0
    print(f'Step 1 passed. CUDA matmul, NMS and backpropagation. Loss {loss.item():.6f}.')


def validate_dinov3():
    if not WEIGHTS.is_file():
        raise SystemExit(f'Step 2 blocked. Missing file: {WEIGHTS}')
    with WEIGHTS.open('rb') as checkpoint:
        digest = hashlib.file_digest(checkpoint, 'sha256').hexdigest()
    print(f'Checkpoint {WEIGHTS.stat().st_size} bytes, SHA-256 {digest}')
    if not digest.startswith('8aa4cbdd'):
        raise SystemExit('Step 2 failed. The expected SHA-256 prefix is 8aa4cbdd.')

    import torch

    model = torch.hub.load(str(PROJECT / 'dinov3/source'), 'dinov3_vitl16', source='local', pretrained=False)
    weights = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    del weights
    print('Step 2 passed. DINOv3 ViT-L/16 weights loaded on CPU with strict=True.', flush=True)

    if not torch.cuda.is_available():
        raise SystemExit('Step 3 blocked. CUDA is unavailable in this process.')
    model = model.eval().to('cuda:0')
    torch.manual_seed(42)
    image = torch.rand(1, 3, 224, 224, device='cuda:0')
    mean = image.new_tensor([.485, .456, .406])[None, :, None, None]
    std = image.new_tensor([.229, .224, .225])[None, :, None, None]
    image = (image - mean) / std
    with torch.inference_mode():
        features = model.forward_features(image)
    torch.cuda.synchronize()
    for key, shape in [('x_norm_clstoken', (1, 1024)), ('x_norm_patchtokens', (1, 196, 1024))]:
        tensor = features[key]
        assert tensor.is_cuda and tuple(tensor.shape) == shape
        assert torch.isfinite(tensor).all().item()
        print(f'{key} {tuple(tensor.shape)}, {tensor.dtype}, {tensor.device}, finite values')
    print('Step 3 passed. CUDA inference on an artificial 224 × 224 RGB image.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['cuda', 'dinov3'])
    args = parser.parse_args()
    if args.step == 'cuda':
        validate_cuda()
    else:
        validate_dinov3()
