# ChainMind: a ChatGPT-style assistant for Web3

ChainMind answers questions about blockchains, crypto, DeFi, wallets, stablecoins, gold tokens and the companies behind them. It runs on a local open-source model, so it is free and works offline.

## What it does

- Chat window with streaming answers, a sidebar of past chats and suggested questions
- A knowledge base of researched notes on 16 Web3 companies and projects (Coinbase, Binance, Kraken, Bitcoin, Ethereum, Solana, BNB Chain, Polygon, Tether, Circle, Uniswap, Aave, Chainlink, MetaMask, Ledger, Paxos), plus notes on gold tokens, BINGOLD/BIGOD and blockchain basics
- Before answering, the bot searches the notes (BM25 keyword search) and gives the best matches to the model
- Honest by design: it says when it is unsure, never asks for seed phrases, and adds "not financial advice" for investment questions

## Tech

- Python, FastAPI (backend)
- Ollama with `llama3.2:3b` (local model)
- Plain HTML, CSS and JavaScript (frontend, no framework)

## Run it on your computer

1. Install [Ollama](https://ollama.com/download) and download the model:
   ```
   ollama pull llama3.2:3b
   ```
2. Create a virtual environment and install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Start the server:
   ```
   uvicorn app.main:app --reload --port 8001
   ```
4. Open http://127.0.0.1:8001

## Add your own knowledge

Drop any `.md` file into the `knowledge/` folder, then open http://127.0.0.1:8001/reload. No restart needed.

## Good to know

- The notes were researched in December 2026. Crypto changes fast, so facts may be out of date.
- The bot does not know live prices.
- Not financial advice.

## Project structure

```
app/
  main.py        backend: search + chat
  static/
    index.html   chat page
knowledge/       Markdown notes the bot reads
requirements.txt
```