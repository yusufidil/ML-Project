"""Run the BBC news classification experiments and export their results."""

import argparse
import os
import tempfile
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parent
SEED = 42
VECTORIZERS = {
    "Bag of Words": CountVectorizer,
    "TF-IDF": TfidfVectorizer,
    "TF-IDF + Chi-Square": TfidfVectorizer,
}
SAMPLES = {
    "business": "The central bank cut interest rates as inflation eased and retail sales slowed.",
    "entertainment": "The director premiered her new film at a festival and won the best picture award.",
    "politics": "Parliament voted on the government's bill after a debate between opposition parties.",
    "sport": "The striker scored twice as his football team won the league match.",
    "tech": "The software company released a security update for its smartphone operating system.",
}


def load_articles(path):
    articles = pd.read_csv(path, usecols=["category", "text"], dtype="string", keep_default_na=False)
    articles.insert(0, "record_id", range(1, len(articles) + 1))
    articles["category"] = articles["category"].str.strip().str.lower()
    tokenize = CountVectorizer().build_analyzer()
    articles["text_key"] = articles["text"].map(lambda text: " ".join(tokenize(text)))

    valid = articles.loc[articles["category"].ne("") & articles["text_key"].ne("")].copy()
    label_counts = valid.groupby("text_key")["category"].transform("nunique")
    consistent = valid.loc[label_counts.eq(1)]
    clean = consistent.drop_duplicates("text_key").drop(columns="text_key")
    print(
        f"Veri: {len(articles)} kayıt, {len(articles) - len(valid)} eksik/boş kayıt, "
        f"{len(valid) - len(consistent)} çelişkili etiketli kayıt, "
        f"{len(consistent) - len(clean)} tekrar, {len(clean)} temiz kayıt."
    )
    return clean


def configurations():
    for representation, vectorizer in VECTORIZERS.items():
        for model in (
            LogisticRegression(max_iter=2000, random_state=SEED),
            MultinomialNB(),
            RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1),
            LinearSVC(max_iter=20000, random_state=SEED),
        ):
            steps = [("vectorizer", vectorizer())]
            if representation == "TF-IDF + Chi-Square":
                steps.append(("selection", SelectPercentile(chi2, percentile=25)))
            steps.append(("classifier", model))
            yield representation, type(model).__name__, Pipeline(steps)


def evaluate(train, test, labels):
    comparison, reports, predictions = [], [], []
    best_cv = -1
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    for representation, model, pipeline in configurations():
        identity = {"representation": representation, "model": model}
        cv_f1 = cross_val_score(
            pipeline, train["text"], train["category"], cv=cv, scoring="f1_macro",
            error_score="raise",
        ).mean()

        start = perf_counter()
        pipeline.fit(train["text"], train["category"])
        training_seconds = perf_counter() - start
        predicted = pipeline.predict(test["text"])
        report = classification_report(
            test["category"], predicted, labels=labels, output_dict=True, zero_division=0,
        )
        vocabulary_size = len(pipeline.named_steps["vectorizer"].vocabulary_)
        selection = pipeline.named_steps.get("selection")
        feature_count = vocabulary_size if selection is None else int(selection.get_support().sum())
        comparison.append({
            **identity,
            "cv_macro_f1": cv_f1,
            "accuracy": report["accuracy"],
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "training_seconds": training_seconds,
            "vocabulary_size": vocabulary_size,
            "feature_count": feature_count,
        })
        reports.extend(
            {**identity, "label": label, **metrics}
            for label, metrics in report.items() if isinstance(metrics, dict)
        )
        predictions.append(pd.DataFrame({
            **identity,
            "record_id": test["record_id"],
            "actual_category": test["category"],
            "predicted_category": predicted,
        }))

        if cv_f1 > best_cv:
            best_cv = cv_f1
            best = (representation, model, pipeline, predicted)
        print(f"{representation:21} {model:24} CV F1={cv_f1:.4f} Test F1={report['macro avg']['f1-score']:.4f}")

    return pd.DataFrame(comparison), pd.concat(predictions, ignore_index=True), pd.DataFrame(reports), best


def save_figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_results(articles, comparison, test, labels, best, output):
    ax = articles["category"].value_counts().sort_index().plot.bar(color="#28686f", rot=0)
    ax.set(title="Category distribution after cleaning", xlabel="Category", ylabel="Articles")
    save_figure(ax.figure, output / "dataset_distribution.png")

    for metric, filename, title, ylabel in (
        ("macro_f1", "model_comparison.png", "Model comparison on the test set", "Macro F1"),
        ("training_seconds", "training_time.png", "Final pipeline fit time", "Seconds"),
    ):
        chart = comparison.pivot(index="model", columns="representation", values=metric)
        ax = chart[list(VECTORIZERS)].plot.bar(figsize=(11, 5), rot=15)
        ax.set(title=title, xlabel=None, ylabel=ylabel)
        if metric == "macro_f1":
            ax.set_ylim(0, 1.05)
        save_figure(ax.figure, output / filename)

    representation, model, _, predicted = best
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        test["category"], predicted, labels=labels, cmap="Blues", colorbar=False,
        xticks_rotation=25, ax=ax,
    )
    ax.set_title(f"Confusion matrix | {model}\n{representation} (selected by training CV)")
    save_figure(fig, output / "confusion_matrix.png")

    selected = comparison.loc[comparison["representation"].eq("TF-IDF + Chi-Square")].iloc[0]
    features = pd.Series([selected["vocabulary_size"], selected["feature_count"]],
                         index=["Before selection", "After selection"])
    ax = features.plot.bar(color=["#367d92", "#985f33"], rot=0)
    ax.bar_label(ax.containers[0], padding=3, fmt="%.0f")
    ax.margins(y=0.15)
    ax.set(title="Chi-square feature selection on training data", ylabel="Features")
    save_figure(ax.figure, output / "feature_selection.png")


def plot_keywords(train, labels, output):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(train["text"])
    words = vectorizer.get_feature_names_out()
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 2.35 * len(labels)), layout="constrained")
    for label, ax in zip(labels, axes):
        in_category = train["category"].eq(label).to_numpy()
        scores, _ = chi2(matrix, in_category)
        # Chi-square also ranks terms depleted in the category. Plot enriched terms.
        enriched = (matrix[in_category].mean(axis=0) > matrix[~in_category].mean(axis=0)).A1
        ranking = pd.Series(scores[enriched], index=words[enriched]).nlargest(8).sort_values()
        ax.barh(ranking.index, ranking.values, color="#28686f")
        ax.set(title=label.capitalize(), xlabel="Chi-square score")
    fig.suptitle("Category keywords from training articles")
    save_figure(fig, output / "top_keywords.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", help="Classify an additional English news excerpt.")
    args = parser.parse_args()

    articles = load_articles(ROOT / "bbc-text.csv")
    labels = sorted(articles["category"].unique())
    train, test = train_test_split(
        articles, test_size=0.2, stratify=articles["category"], random_state=SEED,
    )
    print(f"Eğitim: {len(train)} | Test: {len(test)}")
    comparison, predictions, reports, best = evaluate(train, test, labels)

    output = ROOT / "results"
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".experiment-") as staging:
        stage = Path(staging)
        comparison.sort_values("cv_macro_f1", ascending=False, kind="stable").to_csv(
            stage / "model_comparison.csv", index=False,
        )
        predictions.to_csv(stage / "predictions.csv", index=False)
        reports.to_csv(stage / "classification_reports.csv", index=False)
        plot_results(articles, comparison, test, labels, best, stage)
        plot_keywords(train, labels, stage)
        output.mkdir(exist_ok=True)
        for artifact in stage.iterdir():
            os.replace(artifact, output / artifact.name)

    representation, model, pipeline, _ = best
    print(f"\nEğitim çapraz doğrulamasında en yüksek makro F1: {model} / {representation}")
    sample_predictions = pipeline.predict(list(SAMPLES.values()))
    for expected, prediction in zip(SAMPLES, sample_predictions):
        print(f"Örnek haber | beklenen: {expected:13} tahmin: {prediction}")
    if args.text:
        for article, prediction in zip(args.text, pipeline.predict(args.text)):
            print(f"Özel haber | tahmin: {prediction} | {article}")
    print(f"\nÇıktılar: {output}")


if __name__ == "__main__":
    main()
