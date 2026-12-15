<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f3326,100:e8701a&height=180&section=header&text=Class-Level%20Unlearning&fontColor=ffffff&fontSize=42&fontAlignY=35&desc=Forget%20101%20flower%20classes%2C%20remember%20one&descAlignY=58" alt="Class-Level Unlearning" />

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

**[🚀 Live website](https://nirban-roy.github.io/Class-Level-Unlearning/)**

</div>

A study of whether a 102-class flower classifier can unlearn every class but one.

## ✨ Features

| | |
|---|---|
| 🌸 **One target class** | Keeps bird of paradise, forgets the other 101 |
| 🧠 **Five CNNs** | Built and trained from scratch |
| 🧹 **Five unlearning methods** | Gradient ascent, fine-tuning, SCRUB, SalUn, UNSIR |
| ⚖️ **Fair comparison** | Against a model trained only on the target |
| 💾 **Resumable runs** | Checkpoints saved while training |

## 🔄 How it works

```mermaid
%%{init: {"layout": "dagre"}}%%
flowchart LR
    A(["Oxford 102 Flowers"]):::input --> B["Train on 102 classes"]:::process
    B --> C["Unlearn 101 classes"]:::process
    A --> D["Train target only"]:::data
    C --> E[/"Compare"/]:::output
    D --> E
    classDef input fill:#1D4ED8,stroke:#0B2A6F,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef process fill:#6D28D9,stroke:#3B0F7A,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef data fill:#047857,stroke:#023D2C,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef output fill:#B45309,stroke:#5C2A04,color:#FFFFFF,stroke-width:2px,font-weight:bold
```

## ▶️ Run it

```bash
git clone https://github.com/Nirban-Roy/Class-Level-Unlearning.git
cd Class-Level-Unlearning
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy
python unlearning.py
```

## 🗂️ Directory structure

```text
Class-Level-Unlearning/
├── figures/
├── index.html
└── unlearning.py
```

<div align="center">

Made by **[Nirban Roy](http://www.nirbanroy.com)**

</div>
