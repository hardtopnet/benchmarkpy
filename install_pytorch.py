import subprocess

def install_pytorch():
    try:
        subprocess.check_call([
            'pip3', 'install', 'torch', 'torchvision',
            '--index-url', 'https://download.pytorch.org/whl/cu129'
        ])
        print("PyTorch successfully installed.")
    except subprocess.CalledProcessError as e:
        print(f"Error installing PyTorch: {e}")

if __name__ == "__main__":
    install_pytorch()