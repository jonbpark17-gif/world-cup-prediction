# World Cup Match Prediction Model

A football prediction pipeline that models expected goals (xG), estimates team
strength, simulates matches, and predicts World Cup outcomes.

## Pipeline
Staged: data ingestion → cleaning → xG modelling → feature engineering →
team-strength estimation → match simulation → evaluation.

## Stack
Python, StatsBomb & Sportradar data, pandas/numpy

## Setup
Copy `.env.example` to `.env` and add your API keys. Data is fetched by the
pipeline (not stored in the repo).
