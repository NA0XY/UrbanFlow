import re

html_path = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\landing.html'
css_dest = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\src\LandingPage.css'
jsx_dest = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\src\LandingPage.jsx'

with open(html_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Extract CSS content from <style>...</style>
style_match = re.search(r'<style>(.*?)</style>', content, re.DOTALL)
if style_match:
    css_content = style_match.group(1).strip()
    with open(css_dest, 'w', encoding='utf-8') as f_css:
        f_css.write(css_content)
    print("CSS successfully extracted to src/LandingPage.css")
else:
    print("Could not find style tag in landing.html")

# Extract Body content
body_match = re.search(r'<body>(.*?)<script>', content, re.DOTALL)
if body_match:
    body_content = body_match.group(1).strip()
    # Save a copy of raw body markup for reference
    with open(r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\scratch\raw_body.html', 'w', encoding='utf-8') as f_body:
        f_body.write(body_content)
    print("HTML body extracted to scratch/raw_body.html")
else:
    print("Could not find body or script tag in landing.html")
