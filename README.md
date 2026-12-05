---
title: Waste Sorting from a Photo
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Waste Sorting from a Photo

An app that classifies a photo of a waste item into 6 categories (cardboard,
glass, metal, paper, plastic, trash) to help with sorting.

**Who is it for?** Cities, schools, student residences or companies that want
to reduce sorting mistakes.

**Model:** `yangy50/garbage-classification` (a ViT fine-tuned on a Kaggle
dataset of about 2,500 images). See its model card for limitations.

**Accepted images:** JPG, PNG (including transparent backgrounds), WebP, GIF,
BMP and iPhone HEIC photos.

**Limitations:** dirty or crushed items, mixed materials, cluttered
backgrounds. Built for the Applied Artificial Intelligence course.
