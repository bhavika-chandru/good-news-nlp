import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
final = pd.read_csv("../final_results.csv")
ORDER = ["negativity", "tfidf", "embedding", "deberta", "llm_lora", "ensemble"]
NAMES = ["Negativity rule", "TF-IDF + LR", "Embeddings + LR", "DeBERTa cross-encoder", "Qwen 1.5B + LoRA", "Ensemble (DeBERTa + LoRA)"]
cv = [0.531, 0.641, 0.699, 0.752, 0.753, 0.774]
conf = final[final.eval_set == "confirmatory"].set_index("model").loc[ORDER]
y = np.arange(6)[::-1]; col = ["#1f5fa8" if m == "llm_lora" else "#8c8c8c" for m in ORDER]
fig, ax = plt.subplots(figsize=(6.2, 2.8))
ax.errorbar(conf.accuracy, y, xerr=[conf.accuracy - conf.ci_low, conf.ci_high - conf.accuracy], fmt="none", ecolor=col, elinewidth=2)
ax.scatter(conf.accuracy, y, color=col, zorder=3, s=22, label="Confirmatory set (11,761 pairs), 95% CI")
ax.scatter(cv, y, facecolors="none", edgecolors="black", zorder=3, s=26, linewidths=0.8, label="5-fold CV")
for yy, a in zip(y, conf.accuracy): ax.text(max(a, cv[5 - yy]) + 0.016, yy, f"{a:.3f}", va="center", fontsize=8)
ax.axvline(0.5, ls="--", color="grey", lw=0.8); ax.text(0.503, 5.45, "chance", color="grey", fontsize=8)
ax.set_yticks(y, NAMES); ax.set_xlim(0.47, 0.82); ax.set_xlabel("Accuracy at picking the A/B winner")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, frameon=False, fontsize=7.5); plt.tight_layout(); plt.savefig("fig_accuracy.pdf")
err = pd.read_csv("../error_sample_labelled.csv")
lab = {"curiosity_gap": "Curiosity gap", "more_specific": "Winner more specific", "length_or_style": "Length or style",
       "reader_address": "Reader address", "positive_won": "Positive headline won", "negative_won": "Negative headline won",
       "tiny_wording_change": "Near-identical wording", "emotional_framing": "Emotional framing",
       "topic_knowledge": "Needs topic knowledge", "looks_mislabelled": "Result looks like noise"}
c = pd.crosstab(err.category, err["sample"]); c["total"] = c.sum(1); c = c.sort_values(["total", "confident"]).rename(index=lab)
fig, ax = plt.subplots(figsize=(6.2, 2.7))
ax.barh(c.index, c.confident, color="#1f5fa8", label="60 most confident errors")
ax.barh(c.index, c["random"], left=c.confident, color="#1f5fa8", alpha=0.35, label="60 random errors")
for i, t in enumerate(c.total): ax.text(t + 0.4, i, f"{t} ({t / len(err):.0%})", va="center", fontsize=8)
ax.set_xlabel("Number of errors"); ax.set_xlim(0, 38); ax.legend(frameon=False, loc="lower right", fontsize=7.5)
plt.tight_layout(); plt.savefig("fig_errors.pdf")
