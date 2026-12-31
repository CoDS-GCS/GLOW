# GLOW: Open-World Question Answering over Knowledge Graphs

GLOW answers questions over knowledge graphs that are incomplete, so the answer may not be stored in the graph. A pre-trained GNN predicts candidate answers from the graph structure. An LLM then reasons over these candidates and the related facts. GLOW needs no retrieval and no fine-tuning.

**Paper:** [Leveraging LLM-GNN Integration for Open-World Question Answering over Knowledge Graphs](https://doi.org/10.18653/v1/2026.eacl-long.26), EACL 2026. [arXiv](https://arxiv.org/abs/2604.13979)

**Main result:** GLOW outperforms existing LLM-GNN systems by up to 53.3% and by 38% on average, on standard benchmarks and on GLOW-Bench. GLOW-Bench is our benchmark of 1,000 questions over incomplete knowledge graphs.

[Run GLOW](#scripts) | [Citation](#citation)

<p align="center" width="100%">
  <img src="GLOW-QA.png" alt="GLOW-QA Pipeline Phases" width="600"/>
  <br>
  <em>Fig1: The GLOW-QA Pipeline Phases</em>
</p>
<p style="text-align: center">
<center>
  <h4><em>Table 1: Average accuracy (%) on open-world KGQA tasks, grouped by reasoning hop count.
      <br> GLOW-GN significantly outperforms the baseline methods, especially on both 1-hop and 2-hop questions.
      <br> All methods use Qwen3-8B as the underlying LLM. <br></em></h4>
  <img src="table1.png" style="width: 40%" alt="Average accuracy (%) on open-world KGQA"/>
  </center>
</p>

### scripts
To RUN GLOW-QA Pipelines
```python
python src/GLOW.py  --llm_model  qwen3:8b --dataset_name biokg --runs 3 --glow-v All --top-k 3
```
- <p>llm_model choices=[gpt-4o-mini,deepseek-chat,deepseek-r1,granite3.3,gemini-1.5-flash,llama3.2:3b,qwen3:8b,phi4-mini]</p>
- <p>dataset_name choices=[biokg,linkedIMDB,yago4-person,yago4-creativwork,crunchbase,arxiv2023,ogbnArxiv,ogbnProduct]</p>
- <p>glow-v choices=[L,GCR,GN,G,N,LLM,All]</p>

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{glow,
  author    = {Hussein Abdallah and Ibrahim Abdelaziz and Panos Kalnis and Essam Mansour},
  title     = {Leveraging LLM-GNN Integration for Open-World Question Answering over Knowledge Graphs},
  booktitle = {Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {575--592},
  year      = {2026},
  doi       = {10.18653/v1/2026.eacl-long.26}
}
```

## License

Copyright 2026 Concordia Data Systems (CoDS) Lab, Concordia University, and the authors. Licensed under the [Apache License 2.0](LICENSE).

Third-party code keeps its original license, including the GCR baseline in `baselines/GCR`.
