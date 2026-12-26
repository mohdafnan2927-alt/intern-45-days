import numpy as np

def convolution(image, kernel, stride=1, padding=0):
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    padded_image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    output_height = (
        image_height + 2 * padding - kernel_height
    ) // stride + 1

    output_width = (
        image_width + 2 * padding - kernel_width
    ) // stride + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            region = padded_image[
                i * stride : i * stride + kernel_height,
                j * stride : j * stride + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output


image = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
])

kernel = np.array([
    [1, 0],
    [0, -1]
])

result = convolution(image, kernel)

print("Input Image:")
print(image)

print("\nKernel:")
print(kernel)

print("\nConvolution Output:")
print(result)