# Quantum Decoder — Population Clustering (World Bank)

## Overview
This project fetches World Bank country-level indicators, computes a quantum kernel using PennyLane AngleEmbedding, clusters countries with spectral clustering, and visualizes results.

Indicators:
- SP.POP.TOTL (population) — World Bank
- NY.GDP.PCAP.CD (GDP per capita)
- SP.DYN.LE00.IN (life expectancy)
- SE.ADT.LITR.ZS (adult literacy)

(Indicators & API: World Bank API v2 docs). :contentReference[oaicite:6]{index=6}

## Quickstart
1. Create a python venv and install:
