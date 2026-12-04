---
title: Gela plant leaf checker
emoji: 🌿
colorFrom: green
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: cc-by-sa-3.0
short_description: Check a leaf photo for 38 plant leaf conditions
---

# Gela (گەڵا): plant leaf checker

Take a photo of one leaf and Gela tells you which of 38 leaf conditions of 14 crops it looks like, shows where
the model looked (Grad-CAM), and says when it is not sure. English, Kurdish (Sorani) and Arabic.

The model runs in your browser (ONNX Runtime Web): your photo is not uploaded anywhere.

Model: EfficientNet-B0 fine-tuned on PlantVillage (98.8% on 2,244 held-out lab photos). Made by Naznaz Sami and
Asia Ihsan. Code, training and results: see the GitHub repository linked in the project README.

A student project, not an expert: confirm with an agricultural engineer before treating plants.
