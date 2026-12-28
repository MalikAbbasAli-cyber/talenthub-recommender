---
title: TalentHub Job Recommender API
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# TalentHub Job Recommender API

A FastAPI service that returns ranked open roles for a candidate id or a new profile, with a health check,
clear errors, request logging and an in-memory cache keyed by model and data version.

All data is generated sample data. Open the page at `/` and try candidate `C0001`, or see `/docs` and `/health`.

Source code, evaluation and decision record: https://github.com/MalikAbbasAli-cyber/talenthub-recommender