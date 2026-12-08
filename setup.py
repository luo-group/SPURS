from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).parent
requirements = [
    line.strip()
    for line in (root / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

setup(
    name="spurs",
    version="2.0.0",
    description="Protein stability and function inference with SPURS2 and SPURSx",
    long_description=(root / "README.md").read_text(),
    long_description_content_type="text/markdown",
    author="Ziang Li and Yunan Luo",
    url="https://github.com/luo-group/SPURS",
    license="MIT",
    license_files=["LICENSE", "THIRD_PARTY.md", "licenses/*.txt"],
    python_requires=">=3.9",
    install_requires=requirements,
    packages=find_packages(include=["spurs", "spurs.*"]),
)
