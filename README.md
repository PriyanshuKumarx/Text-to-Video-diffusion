
# Text-to-Video Diffusion Generator

A lightweight PyTorch-based **Text-to-Video Diffusion Model** that converts text prompts into short AI‑generated video clips.

This project is designed to be **minimal, fast, and runnable on GPUs with 4GB VRAM** (RTX 3050, GTX 1650, etc.).  
It uses a custom video U‑Net, DDPM sampling, CLIP text embeddings, and a simple scheduler.

---

## 🚀 Features
- Text‑to‑video synthesis using diffusion models  
- CLIP text encoder for prompt conditioning  
- Custom lightweight U‑Net video generator  
- DDPM sampling & classifier‑free guidance  
- Trains on small toy datasets  
- Generates MP4 & GIF outputs  
- Works on low VRAM GPUs (4GB)

---

## 📂 Project Structure

```
text2video_minimal/
│── src/
│   ├── models/
│   │   ├── unet_video.py       # Video U-Net
│   │   ├── text_encoder.py     # CLIP text encoder
│   ├── scheduler.py            # Beta scheduler for diffusion
│   ├── generator.py            # VideoGenerator (training + sampling)
│   ├── train.py                # Training script
│   ├── sample.py               # Video generation from prompt
│── checkpoints/                # Model weights saved here
│── README.md
```

---

## 🛠 Installation

```bash
git clone https://github.com/yourusername/text2video_minimal.git
cd text2video_minimal

pip install -r requirements.txt
```

**Required packages:**
- torch
- torchvision
- numpy
- pillow
- opencv-python
- tqdm
- clip
- imageio

---

## 🎥 Training the Model

Place your training videos (or extracted frames) inside:

```
data/train/
```

Then run:

```bash
python src/train.py
```

Checkpoints will be saved inside:

```
checkpoints/ckpt_epoch_XX.pth
```

---

## ✨ Generate Video From Text

```bash
python src/sample.py --prompt "a cat dancing in space" --output out.mp4
```

The model will:
1. Encode the text prompt using CLIP  
2. Create an initial noise video  
3. Run reverse diffusion  
4. Save the generated video  

---

## 📦 Output Formats
The generator supports:
- `.mp4`
- `.gif`

Example:

```bash
python src/sample.py --prompt "a robot walking on the beach" --gif result.gif
```

---

## 👍 Recommended GPU Settings
- VRAM: **4GB minimum**
- Resolution: **64×64 or 96×96**
- Video length: **8–16 frames**

You can increase resolution later when VRAM allows.

---

## 📜 License
This project is open-source under the MIT license.

---

## ⭐ Contribution
Pull requests are welcome!  
If you build something cool with this model, feel free to open an issue or share results.

---

## 🔗 Author
Created by **Priyanshu Kumar**  
AI/ML Developer  
