css_path = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\src\LandingPage.css'

with open(css_path, 'r', encoding='utf-8') as f:
    css = f.read()

# Replace global selectors with scoped ones
css = css.replace('\n    * {', '\n    .landing-page-wrapper * {')
css = css.replace('\n    html {', '\n    .landing-page-wrapper {')
css = css.replace('\n    body {', '\n    .landing-page-wrapper {')
css = css.replace('\n    h1, h2, h3, h4 {', '\n    .landing-page-wrapper h1, .landing-page-wrapper h2, .landing-page-wrapper h3, .landing-page-wrapper h4 {')
css = css.replace('\n    p {', '\n    .landing-page-wrapper p {')

# Let's check if there are standard resets at the start of the file:
css = css.replace('\n* {', '\n.landing-page-wrapper * {')
css = css.replace('\nhtml {', '\n.landing-page-wrapper {')
css = css.replace('\nbody {', '\n.landing-page-wrapper {')
css = css.replace('\nh1, h2, h3, h4 {', '\n.landing-page-wrapper h1, .landing-page-wrapper h2, .landing-page-wrapper h3, .landing-page-wrapper h4 {')
css = css.replace('\np {', '\n.landing-page-wrapper p {')

with open(css_path, 'w', encoding='utf-8') as f:
    f.write(css)

print("LandingPage.css successfully scoped under .landing-page-wrapper")
