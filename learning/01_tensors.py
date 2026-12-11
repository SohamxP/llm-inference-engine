import torch


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
    b = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.float32)

    product = a @ b
    print("Matrix multiplication:", product, product.shape)
    torch.testing.assert_close(product, torch.tensor([[58., 64.], [139., 154.]]))

    bias = torch.tensor([10., 20., 30.])
    print("Broadcasting:", a + bias)
    torch.testing.assert_close(a + bias, torch.tensor([[11., 22., 33.], [14., 25., 36.]]))

    print("Transpose:", a.T)
    print("Reshape:", a.reshape(3, 2))
    assert a.T.shape == a.reshape(3, 2).shape
    assert not torch.equal(a.T, a.reshape(3, 2))

    gpu_product = a.to(device) @ b.to(device)
    torch.testing.assert_close(gpu_product.cpu(), product)
    print("Device:", device, gpu_product)

    x = torch.tensor([1., 2., 3.], device=device, requires_grad=True)
    loss = (x ** 2).sum()
    loss.backward()
    torch.testing.assert_close(x.grad.cpu(), torch.tensor([2., 4., 6.]))
    print("Gradients:", x.grad)


if __name__ == "__main__":
    main()
