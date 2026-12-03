from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

RANDOM_STATE = 42
ARCHIVE_FILENAME = "improved+spiral+test+using+digitized+graphics+tablet+for+monitoring+parkinson+s+disease.zip"
COLUMNS = ["x", "y", "z", "pressure", "angle", "time", "testid"]
CLASS_TO_INT = {"Healthy": 0, "PWP": 1}
INT_TO_CLASS = {value: key for key, value in CLASS_TO_INT.items()}
TESTS = {0: "static", 1: "dynamic"}


def get_class_from_path(name: str) -> str | None:
    parts = [part.lower() for part in PurePosixPath(name).parts]
    if "healthy" in parts:
        return "Healthy"
    if "pwp" in parts:
        return "PWP"
    return None


def extract_test_features(group: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Calculate stable participant-level features for one spiral test."""
    group = group.copy()
    for column in COLUMNS:
        group[column] = pd.to_numeric(group[column], errors="coerce")

    pressure = group["pressure"].dropna().to_numpy(dtype=float)
    angle = group["angle"].dropna().to_numpy(dtype=float)

    if len(pressure) < 2 or len(angle) < 2:
        raise ValueError(f"Test {prefix!r} contains too few valid measurements.")

    # Pressure (0..1023) describes pen pressure. Angle is the grip angle.
    return {
        f"{prefix}_pressure_mean": float(np.mean(pressure)),
        f"{prefix}_pressure_std": float(np.std(pressure, ddof=0)),
        f"{prefix}_angle_std": float(np.std(angle, ddof=0)),
    }


def load_dataset(archive_path: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Read one observation per participant from the source archive."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path.resolve()}")

    observations: list[dict[str, Any]] = []
    labels: list[int] = []
    summary: list[dict[str, Any]] = []

    with zipfile.ZipFile(archive_path, "r") as archive:
        text_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".txt") and "/data/" in name.lower()
        ]
        for name in sorted(text_files):
            class_name = get_class_from_path(name)
            if class_name is None:
                continue

            raw = archive.read(name)
            data = pd.read_csv(
                io.BytesIO(raw),
                sep=";",
                header=None,
                names=COLUMNS,
                engine="python",
            )
            if data.shape[1] != 7:
                raise ValueError(f"Expected 7 columns in {name}, found {data.shape[1]}.")

            data["testid"] = pd.to_numeric(data["testid"], errors="coerce")
            row: dict[str, Any] = {"participant": PurePosixPath(name).stem}
            participant_summary: dict[str, Any] = {
                "participant": PurePosixPath(name).stem,
                "class": class_name,
                "total_rows": int(len(data)),
            }

            # Both Test ID 0 and Test ID 1 are present for all 40 participants.
            # Test ID 2 is not consistently present, so it is not used here.
            for test_id, prefix in TESTS.items():
                test_data = data.loc[data["testid"] == test_id]
                if test_data.empty:
                    raise ValueError(
                        f"{PurePosixPath(name).name} has no Test ID {test_id}. "
                        "This program expects both spiral tests (0 and 1)."
                    )
                row.update(extract_test_features(test_data, prefix))
                participant_summary[f"{prefix}_rows"] = int(len(test_data))

            observations.append(row)
            labels.append(CLASS_TO_INT[class_name])
            participant_summary["class"] = class_name
            summary.append(participant_summary)

    if not observations:
        raise ValueError("No Healthy/PWP data files found in the ZIP archive.")

    X = pd.DataFrame(observations).set_index("participant").sort_index()
    y = pd.Series(labels, index=[row["participant"] for row in observations], name="true_class")
    y = y.reindex(X.index)
    summary_df = pd.DataFrame(summary).sort_values("participant").reset_index(drop=True)

    if len(X) != 40:
        print(f"Warning: expected 40 participants according to the dataset description; found {len(X)}.")
    return X, y, summary_df


def matched_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy after optimal one-to-one matching of cluster IDs to class IDs."""
    true_classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    matrix = np.zeros((len(true_classes), len(clusters)), dtype=int)
    for i, true_class in enumerate(true_classes):
        for j, cluster in enumerate(clusters):
            matrix[i, j] = int(np.sum((y_true == true_class) & (y_pred == cluster)))
    row_ind, col_ind = linear_sum_assignment(-matrix)
    return float(matrix[row_ind, col_ind].sum() / len(y_true))


def evaluate_clustering(
    X_scaled: np.ndarray, y_true: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    labels = np.asarray(labels)
    non_noise = labels != -1
    normal_clusters = np.unique(labels[non_noise])
    n_clusters = int(len(normal_clusters))
    noise_fraction = float(np.mean(~non_noise))

    sil = np.nan
    dbi = np.nan
    ch = np.nan
    # For DBSCAN, internal indices are calculated on non-noise points only.
    if n_clusters >= 2 and int(non_noise.sum()) > n_clusters:
        try:
            sil = float(silhouette_score(X_scaled[non_noise], labels[non_noise]))
            dbi = float(davies_bouldin_score(X_scaled[non_noise], labels[non_noise]))
            ch = float(calinski_harabasz_score(X_scaled[non_noise], labels[non_noise]))
        except ValueError:
            pass

    return {
        "n_clusters": n_clusters,
        "noise_fraction": noise_fraction,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "calinski_harabasz": ch,
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "NMI": float(normalized_mutual_info_score(y_true, labels)),
        "matched_accuracy": matched_accuracy(y_true, labels),
    }


def run_grid_search(X_scaled: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    """Run parameter experiments for four clustering families."""
    results: list[dict[str, Any]] = []

    def add_result(algorithm: str, parameters: str, labels: np.ndarray) -> None:
        row = {"algorithm": algorithm, "parameters": parameters}
        row.update(evaluate_clustering(X_scaled, y_true, labels))
        results.append(row)

    # K-Means: compare the number of clusters. k=2 is the expected final setting.
    for k in (2, 3, 4, 5):
        model = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        add_result("K-Means", f"n_clusters={k}, n_init=30", model.fit_predict(X_scaled))

    # Agglomerative clustering: compare linkages and cluster counts.
    for linkage in ("ward", "complete", "average"):
        for k in (2, 3, 4):
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            add_result(
                "Agglomerative",
                f"n_clusters={k}, linkage={linkage}",
                model.fit_predict(X_scaled),
            )

    # Gaussian mixture: compare covariance assumptions and component counts.
    for covariance in ("full", "diag", "spherical", "tied"):
        for k in (2, 3, 4):
            model = GaussianMixture(
                n_components=k,
                covariance_type=covariance,
                reg_covar=1e-4,
                n_init=10,
                random_state=RANDOM_STATE,
            )
            model.fit(X_scaled)
            add_result(
                "Gaussian Mixture",
                f"n_components={k}, covariance_type={covariance}, reg_covar=1e-4",
                model.predict(X_scaled),
            )

    # DBSCAN: eps values are derived from k-nearest-neighbour distance quantiles.
    for min_samples in (3, 4, 5, 6):
        nearest = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
        distances, _ = nearest.kneighbors(X_scaled)
        k_distances = distances[:, -1]
        for quantile in (40, 50, 60, 70, 80, 90, 95):
            eps = float(np.percentile(k_distances, quantile))
            model = DBSCAN(eps=eps, min_samples=min_samples)
            add_result(
                "DBSCAN",
                f"eps={eps:.6f}, min_samples={min_samples}, k_distance_quantile={quantile}",
                model.fit_predict(X_scaled),
            )

    return pd.DataFrame(results)


def find_dbscan_silhouette_choice(
    grid: pd.DataFrame,
) -> pd.Series:
    candidates = grid.loc[
        (grid["algorithm"] == "DBSCAN")
        & grid["silhouette"].notna()
        & (grid["n_clusters"] >= 2)
    ].copy()
    if candidates.empty:
        raise RuntimeError("DBSCAN did not produce a valid solution with at least two clusters.")
    # The chosen DBSCAN setting maximizes silhouette; noise share is shown separately.
    return candidates.sort_values(
        ["silhouette", "noise_fraction"], ascending=[False, True]
    ).iloc[0]


def get_best_model_predictions(
    X_scaled: np.ndarray, dbscan_row: pd.Series
) -> dict[str, np.ndarray]:
    models = {
        "K-Means": KMeans(n_clusters=2, n_init=30, random_state=RANDOM_STATE),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=2, linkage="ward"),
        "Gaussian Mixture (spherical)": GaussianMixture(
            n_components=2,
            covariance_type="spherical",
            reg_covar=1e-4,
            n_init=10,
            random_state=RANDOM_STATE,
        ),
    }
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        if isinstance(model, GaussianMixture):
            model.fit(X_scaled)
            predictions[name] = model.predict(X_scaled)
        else:
            predictions[name] = model.fit_predict(X_scaled)

    # Parse the exact eps/min_samples setting found by the DBSCAN parameter search.
    eps = float(str(dbscan_row["parameters"]).split("eps=")[1].split(",")[0])
    min_samples = int(str(dbscan_row["parameters"]).split("min_samples=")[1].split(",")[0])
    predictions["DBSCAN"] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
    return predictions


def make_cluster_to_class_map(y_true: np.ndarray, clusters: np.ndarray) -> dict[int, str]:
    true_ids = np.array(sorted(np.unique(y_true)))
    cluster_ids = np.array(sorted(np.unique(clusters)))
    matrix = np.zeros((len(true_ids), len(cluster_ids)), dtype=int)
    for i, true_id in enumerate(true_ids):
        for j, cluster_id in enumerate(cluster_ids):
            matrix[i, j] = int(np.sum((y_true == true_id) & (clusters == cluster_id)))
    rows, cols = linear_sum_assignment(-matrix)
    mapping: dict[int, str] = {}
    for row, col in zip(rows, cols):
        mapping[int(cluster_ids[col])] = INT_TO_CLASS[int(true_ids[row])]
    return mapping


def show_plots(
    X_scaled: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    comparison: pd.DataFrame,
    scaling_comparison: pd.DataFrame,
    best_algorithm: str,
) -> None:
    """Display all experiment plots interactively; do not save files."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pca.fit_transform(X_scaled)

    # PCA plot by known class (labels are only used for visualization/evaluation).
    fig, ax = plt.subplots(figsize=(8, 6))
    for class_id, class_name in INT_TO_CLASS.items():
        mask = y_true == class_id
        ax.scatter(points[mask, 0], points[mask, 1], label=class_name, s=65, alpha=0.8)
    ax.set_title("PCA: participants by known class")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    # PCA plot by the best clustering algorithm.
    best_labels = predictions[best_algorithm]
    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster_id in sorted(np.unique(best_labels)):
        mask = best_labels == cluster_id
        ax.scatter(points[mask, 0], points[mask, 1], label=f"Cluster {cluster_id}", s=65, alpha=0.8)
    ax.set_title(f"PCA: {best_algorithm}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    # Comparison of clustering algorithms.
    plot_data = comparison.set_index("algorithm")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [
        ("silhouette", "Silhouette"),
        ("ARI", "Adjusted Rand Index"),
        ("matched_accuracy", "Matched accuracy"),
    ]
    for ax, (metric, title) in zip(axes, metrics):
        values = plot_data[metric].fillna(0)
        ax.bar(values.index, values.values)
        ax.set_title(title)
        ax.set_ylim(0, max(1.0, float(values.max()) * 1.15))
        ax.tick_params(axis="x", rotation=75)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Comparison of clustering algorithms")
    fig.tight_layout()

    # Comparison of scaling methods for the same Agglomerative Ward model.
    scale_data = scaling_comparison.set_index("scaler")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    scale_metrics = [
        ("silhouette", "Silhouette"),
        ("ARI", "Adjusted Rand Index"),
        ("matched_accuracy", "Matched accuracy"),
    ]
    for ax, (metric, title) in zip(axes, scale_metrics):
        values = scale_data[metric].fillna(0)
        ax.bar(values.index, values.values)
        ax.set_title(title)
        ax.set_ylim(0, max(1.0, float(values.max()) * 1.15))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Comparison of feature scaling methods (Agglomerative Ward)")
    fig.tight_layout()

    # Confusion matrix after optimal matching of cluster IDs to known classes.
    mapping = make_cluster_to_class_map(y_true, best_labels)
    mapped = np.array([
        CLASS_TO_INT.get(mapping.get(int(cluster), "Unknown"), -1)
        for cluster in best_labels
    ])
    cm = confusion_matrix(y_true, mapped, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{best_algorithm}: matched cluster labels")
    ax.set_xlabel("Assigned class")
    ax.set_ylabel("True class")
    ax.set_xticks([0, 1], ["Healthy", "PWP"])
    ax.set_yticks([0, 1], ["Healthy", "PWP"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    # Blocks execution until the user closes the plot windows.
    plt.show()

def print_parameter_experiments(grid: pd.DataFrame, top_n: int = 3) -> None:
    """Print the top parameter configurations by internal Silhouette score."""
    print("\n" + "=" * 88)
    print("ПОДБОР ПАРАМЕТРОВ (лучшие варианты по Silhouette)")
    print("=" * 88)
    for algorithm in grid["algorithm"].unique():
        candidates = grid.loc[
            (grid["algorithm"] == algorithm)
            & grid["silhouette"].notna()
            & (grid["n_clusters"] >= 2)
        ].sort_values(["silhouette", "noise_fraction"], ascending=[False, True]).head(top_n)
        print(f"\n{algorithm}:")
        if candidates.empty:
            print("  Нет допустимых конфигураций с двумя и более кластерами.")
            continue
        view = candidates[["parameters", "n_clusters", "noise_fraction", "silhouette", "ARI"]].copy()
        view["noise_fraction"] = view["noise_fraction"].map(lambda x: f"{x:.1%}")
        for col in ("silhouette", "ARI"):
            view[col] = view[col].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        print(view.to_string(index=False))


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    archive_path = script_dir / ARCHIVE_FILENAME

    print("=" * 88)
    print("КЛАСТЕРИЗАЦИЯ ДАННЫХ IMPROVED SPIRAL TEST")
    print("=" * 88)
    print(f"Архив данных: {archive_path}")

    if not archive_path.exists():
        raise FileNotFoundError(
            "Не найден архив с исходными данными. Поместите ZIP-файл рядом с "
            "clustering_parkinson.py или измените ARCHIVE_FILENAME в начале программы.\n"
            f"Ожидаемый путь: {archive_path}"
        )

    print("\n[1/5] Чтение архива и извлечение признаков...")
    X, y_series, summary_df = load_dataset(archive_path)
    y_true = y_series.to_numpy(dtype=int)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    print(f"Участников: {len(X)}")
    print(f"Количество признаков: {X.shape[1]}")
    print("Распределение исходных классов (используется только для оценки):")
    for class_name, count in summary_df["class"].value_counts().items():
        print(f"  {class_name}: {count}")
    print("Признаки:", ", ".join(X.columns))

    print("\n[2/5] Масштабирование признаков...")
    standard_scaler = StandardScaler()
    X_scaled = standard_scaler.fit_transform(X)

    print("\n[3/5] Эксперименты с алгоритмами и параметрами...")
    grid = run_grid_search(X_scaled, y_true)
    print(f"Всего проверено конфигураций: {len(grid)}")
    print_parameter_experiments(grid, top_n=3)

    dbscan_row = find_dbscan_silhouette_choice(grid)
    predictions = get_best_model_predictions(X_scaled, dbscan_row)

    selected_rows: list[dict[str, Any]] = []
    parameter_descriptions = {
        "K-Means": "n_clusters=2, n_init=30, random_state=42",
        "Agglomerative (Ward)": "n_clusters=2, linkage='ward'",
        "Gaussian Mixture (spherical)": "n_components=2, covariance_type='spherical', reg_covar=1e-4, n_init=10",
        "DBSCAN": str(dbscan_row["parameters"]),
    }
    for algorithm, labels in predictions.items():
        metric = evaluate_clustering(X_scaled, y_true, labels)
        selected_rows.append({
            "algorithm": algorithm,
            "parameters": parameter_descriptions[algorithm],
            **metric,
        })
    comparison = pd.DataFrame(selected_rows)

    print("\n[4/5] Сравнение выбранных конфигураций и методов масштабирования...")
    scaling_rows: list[dict[str, Any]] = []
    for scaler_name, scaler in (
        ("StandardScaler", StandardScaler()),
        ("RobustScaler", RobustScaler()),
        ("MinMaxScaler", MinMaxScaler()),
    ):
        transformed = scaler.fit_transform(X)
        labels = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(transformed)
        scaling_rows.append({
            "scaler": scaler_name,
            **evaluate_clustering(transformed, y_true, labels),
        })
    scaling_comparison = pd.DataFrame(scaling_rows)

    # The ARI is calculated only after clustering, for external evaluation.
    best_row = comparison.sort_values("ARI", ascending=False).iloc[0]
    best_algorithm = str(best_row["algorithm"])
    best_labels = predictions[best_algorithm]
    mapping = make_cluster_to_class_map(y_true, best_labels)
    mapped_classes = [mapping.get(int(cluster), "Unmatched") for cluster in best_labels]
    true_class_names = [INT_TO_CLASS[int(value)] for value in y_true]
    assignments = pd.DataFrame({
        "participant": X.index,
        "true_class": true_class_names,
        "cluster_id": best_labels,
        "cluster_as_class": mapped_classes,
        "correct_after_matching": [
            predicted == true
            for predicted, true in zip(mapped_classes, true_class_names)
        ],
    }).set_index("participant")

    print("\n" + "=" * 88)
    print("РЕЗУЛЬТАТЫ МАСШТАБИРОВАНИЯ")
    print("=" * 88)
    scale_view = scaling_comparison[[
        "scaler", "silhouette", "ARI", "NMI", "matched_accuracy"
    ]].copy()
    scale_view = scale_view.rename(columns={
        "scaler": "Scaler",
        "silhouette": "Silhouette",
        "ARI": "ARI",
        "NMI": "NMI",
        "matched_accuracy": "Accuracy",
    })
    print(scale_view.round(3).to_string(index=False))

    print("\n" + "=" * 88)
    print("СРАВНЕНИЕ АЛГОРИТМОВ КЛАСТЕРИЗАЦИИ")
    print("=" * 88)
    comparison_view = comparison[[
        "algorithm", "n_clusters", "noise_fraction", "silhouette", "ARI", "NMI", "matched_accuracy"
    ]].copy()
    comparison_view = comparison_view.rename(columns={
        "algorithm": "Algorithm",
        "n_clusters": "Clusters",
        "noise_fraction": "Noise",
        "silhouette": "Silhouette",
        "ARI": "ARI",
        "NMI": "NMI",
        "matched_accuracy": "Accuracy",
    })
    print(comparison_view.round(3).to_string(index=False))

    print("\nПараметры сравниваемых конфигураций:")
    for _, row in comparison.iterrows():
        print(f"  {row['algorithm']}: {row['parameters']}")

    print("\n" + "=" * 88)
    print("ЛУЧШИЙ РЕЗУЛЬТАТ ПО ARI")
    print("=" * 88)
    print(f"Алгоритм: {best_algorithm}")
    print(f"Параметры: {best_row['parameters']}")
    print(f"Silhouette: {best_row['silhouette']:.3f}")
    print(f"ARI: {best_row['ARI']:.3f}")
    print(f"NMI: {best_row['NMI']:.3f}")
    print(f"Точность после сопоставления кластеров: {best_row['matched_accuracy']:.1%}")
    correct_count = int(assignments["correct_after_matching"].sum())
    print(f"Правильно сопоставлено участников: {correct_count} из {len(assignments)}")

    print("\nМатрица ошибок (строки — исходный класс, столбцы — класс после сопоставления):")
    cm_mapping = make_cluster_to_class_map(y_true, best_labels)
    mapped_numeric = np.array([
        CLASS_TO_INT.get(cm_mapping.get(int(cluster), "Unknown"), -1)
        for cluster in best_labels
    ])
    cm = confusion_matrix(y_true, mapped_numeric, labels=[0, 1])
    print(pd.DataFrame(
        cm,
        index=["Healthy (true)", "PWP (true)"],
        columns=["Healthy (predicted)", "PWP (predicted)"],
    ).to_string())

    wrong = assignments.loc[~assignments["correct_after_matching"]]
    if wrong.empty:
        print("\nОшибочно сгруппированных участников нет.")
    else:
        print("\nУчастники, для которых кластер не совпал с исходной группой:")
        print(wrong.to_string())

    print("\n[5/5] Построение графиков. Закройте окна графиков, чтобы завершить программу.")
    show_plots(
        X_scaled,
        y_true,
        predictions,
        comparison,
        scaling_comparison,
        best_algorithm,
    )
    print("\nЭксперимент завершён.")


if __name__ == "__main__":
    main()
