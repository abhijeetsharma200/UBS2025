# Autonomous Web Agent

This project is an autonomous agent that can interact with web pages.

## Prerequisites

You need to have the language model server running. Here is an example command:

```bash
/build/bin/llama-server \
    -m /workspace/gpt-oss-20b/gpt-oss-20b-mxfp4.gguf \
    --host 0.0.0.0 \
    --port 8000 \
    -ngl 99 \
    --jinja \
    -c 16384
```

## Running the Application

Once the model server is running, you can start the application with Streamlit:

```bash
streamlit run app.py
```