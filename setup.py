from setuptools import setup

setup(
    name="pixgs",
    url='https://github.com/jaco-bro/pixgs',
    author_email="backupjjoe@gmail.com",
    author="J Joe",
    license="Apache-2.0",
    version="0.0.1a0",
    readme="README.md",
    description="PixGS: Pixel-Space Diffusion for Direct 3D Gaussian Splat Generation",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    python_requires=">=3.11",
    install_requires=['torch'],
    py_modules=["main"],
    entry_points={"console_scripts": ["pixgs=main:main"]},
)
