# 🚀 Autonomous Web Agent Framework 🤖

Welcome to the future of web interaction! This project provides a powerful and flexible framework for building autonomous agents that can navigate and interact with complex web environments. Think of it as a smart browser that can understand goals, make decisions, and complete tasks on your behalf.

![Agent in Action (Conceptual)](https://media.giphy.com/media/l41lI4bY4nQ1OaIhO/giphy.gif)

This agent is designed to run on high-performance infrastructure like **[RunPod](https://runpod.io)**, leveraging the power of cutting-edge open-source language models. We're currently optimized for an `OSS20B` equivalent model with an OpenAI-compatible API.

---

## ✨ What is This?

This isn't just another scraper or bot. It's a sophisticated AI agent built on deep learning principles. The core of this project is an agent that uses models like BERT and RNNs to:

-   **Perceive:** Understand the content of a web page (`observation`).
-   **Reason:** Comprehend a given goal or `intent`.
-   **Act:** Decide on the next best action to take (e.g., `click[button]`, `search[query]`).

The current implementation is inspired by the "Webshop" environment, where the agent learns to navigate an e-commerce site to find and purchase products based on a user's request.

---

## 🛠️ Tech Stack & Architecture

-   **Core Framework:** Python 3.10+
-   **Machine Learning:** PyTorch
-   **NLP & Embeddings:** Hugging Face `transformers` & `tokenizers`
-   **Neural Networks:**
    -   `BERT`: For deep contextual understanding of web page content.
    -   `RNN/GRU`: As an alternative architecture for processing sequential observations.
-   **Core Agent Logic:** Found in `agent.py`, this class handles state construction, action selection (using various strategies like `softmax`, `greedy`, `eps-greedy`), and model training via reinforcement learning (`DQN`).
-   **Hosting:** Optimized for GPU instances on platforms like RunPod.
-   **LLM Backend:** Connects to any OpenAI-compatible API endpoint.

---

## 🏎️ Getting Started

Ready to unleash your own agent? Here's how to get set up on a platform like RunPod.

### 1. Environment Setup

First, clone the repository to your instance:
```bash
git clone <your-repo-url>
cd <your-repo-name>
```

### 2. Dependencies

Install the required Python packages. We recommend using a virtual environment.

```bash
python -m venv venv
source venv/bin/activate
pip install torch transformers
# Note: A full requirements.txt will be added soon!
```

### 3. Configure Your LLM

The agent needs to connect to your powerful OSS model. Set the following environment variables to point to your RunPod OpenAI-compatible endpoint:

```bash
export OPENAI_API_BASE="http://localhost:8000/v1" # Or your custom endpoint
export OPENAI_API_KEY="sk-your-key-here" # Can be any string for local models
```

---

## 🚀 Running the Agent

The main entry point is `app.py`. You can launch the agent with various configurations.

Here's an example of how to run the agent using the BERT-based network:

```bash
python app.py \
    --network bert \
    --bert_path 'bert-base-uncased' \
    --output_dir './agent_output' \
    --learning_rate 1e-5 \
    --w_pg 1.0 \
    --w_td 1.0 \
    --w_il 0.1 \
    --w_en 0.01
```

The agent will then start its `observe -> reason -> act` loop to accomplish its programmed goals.

---

## 🔧 Configuration

You can customize the agent's behavior through command-line arguments passed to `app.py`. Key arguments (inferred from `agent.py`) include:

-   `--network`: The neural network to use (`rnn` or `bert`).
-   `--embedding_dim`: Dimension for the token embeddings.
-   `--hidden_dim`: Size of the hidden layers in the RNN.
-   `--learning_rate`: The learning rate for the Adam optimizer.
-   `--output_dir`: Where to save model checkpoints and logs.
-   ... and many more! Dive into `app.py` and `agent.py` to see all the possibilities.

---

## 🤝 Contributing

We're building the next generation of autonomous systems, and we welcome contributors! Feel free to open an issue to report bugs, suggest features, or submit a pull request.

---

## 📄 License

This project is licensed under the terms of the LICENSE file.
