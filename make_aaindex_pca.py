import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler


def main():
    input_path = "datasets/aaindex1.csv"
    output_path = "datasets/aaindex_pca.csv"
    n_components = 20

    df = pd.read_csv(input_path)

    if "AA" not in df.columns:
        raise ValueError("aaindex1.csv must contain an 'AA' column")

    aa = df["AA"].copy()
    X = df.drop(columns=["AA"])

    # 숫자형 변환
    X = X.apply(pd.to_numeric, errors="coerce")

    # 결측치가 있으면 컬럼 평균으로 채움
    X = X.fillna(X.mean())

    # residue별 feature 정규화
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA 20차원
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    pca_cols = [f"PC{i+1}" for i in range(n_components)]
    df_pca = pd.DataFrame(X_pca, columns=pca_cols)
    df_pca.insert(0, "AA", aa)

    df_pca.to_csv(output_path, index=False)

    explained = pca.explained_variance_ratio_.sum()
    print(f"Saved: {output_path}")
    print(f"Shape: {df_pca.shape}")
    print(f"Total explained variance ratio: {explained:.4f}")


if __name__ == "__main__":
    main()