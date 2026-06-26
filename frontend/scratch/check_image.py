from PIL import Image

path = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\public\earth-horizon.png'

try:
    with Image.open(path) as img:
        print(f"Dimensions: {img.size[0]}x{img.size[1]} (Aspect ratio: {img.size[0]/img.size[1]:.2f})")
except Exception as e:
    print(f"Error reading image: {e}")
