import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors


def cartesian_grid_sampling(n_per_dim=10):
    """
    笛卡尔积采样：在 [0,1]x[0,1] 上生成规则网格点
    n_per_dim=10 时，总点数为 10*10=100
    """
    x = np.linspace(0, 1, n_per_dim)  # x的shape为 (n_per_dim,)
    y = np.linspace(0, 1, n_per_dim)  # y的shape为 (n_per_dim,)
    xx, yy = np.meshgrid(x, y)  # xx和yy的shape为 (n_per_dim, n_per_dim)
    points = np.column_stack(
        [xx.ravel(), yy.ravel()]
    )  # points.shape = (n_per_dim*n_per_dim, 2)
    return points


def lhs_sampling_2d(n_samples=100, seed=42):
    """
    二维 LHS 采样
    每一维都分成 n_samples 个区间，每个区间取一个样本，然后随机打乱配对
    """
    rng = np.random.default_rng(seed)

    # 每个维度上都在各自的小区间内随机取一点
    x = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
    y = (np.arange(n_samples) + rng.random(n_samples)) / n_samples

    # 分别打乱，形成 LHS
    rng.shuffle(x)
    rng.shuffle(y)

    points = np.column_stack([x, y])
    return points


def nearest_neighbor_distances(points):
    """
    计算每个点到最近邻点的距离
    """
    nbrs = NearestNeighbors(n_neighbors=2)
    nbrs.fit(points)  # 要求points是一个二维数组，shape为 (n_samples, n_features)
    distances, _ = nbrs.kneighbors(points)
    # 第0列是自己到自己的距离=0，第1列才是最近邻距离
    return distances[:, 1]


def coverage_metric(points, grid_size=100):
    """
    粗略覆盖性指标：
    在区域 [0,1]x[0,1] 上均匀取很多测试点，
    计算这些测试点到最近采样点的距离，求平均值/最大值。
    值越小，说明覆盖越好。
    """
    xs = np.linspace(0, 1, grid_size)
    ys = np.linspace(0, 1, grid_size)
    xx, yy = np.meshgrid(xs, ys)
    test_points = np.column_stack([xx.ravel(), yy.ravel()])

    nbrs = NearestNeighbors(n_neighbors=1)
    nbrs.fit(points)
    distances, _ = nbrs.kneighbors(test_points)
    distances = distances.ravel()

    return {"mean_cover_dist": distances.mean(), "max_cover_dist": distances.max()}


def print_metrics(name, points):
    nn_dist = nearest_neighbor_distances(points)
    cover = coverage_metric(points)

    print(f"===== {name} =====")
    print(f"点数: {len(points)}")
    print(f"最近邻距离 - 均值: {nn_dist.mean():.4f}")
    print(f"最近邻距离 - 标准差: {nn_dist.std():.4f}")
    print(f"覆盖距离 - 平均值: {cover['mean_cover_dist']:.4f}")
    print(f"覆盖距离 - 最大值: {cover['max_cover_dist']:.4f}")
    print()


def plot_comparison(cart_points, lhs_points):
    cart_nn = nearest_neighbor_distances(cart_points)
    lhs_nn = nearest_neighbor_distances(lhs_points)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. 笛卡尔积采样散点图
    axes[0, 0].scatter(cart_points[:, 0], cart_points[:, 1], s=35)
    axes[0, 0].set_title("Cartesian Grid Sampling (10x10 = 100 points)")
    axes[0, 0].set_xlim(0, 1)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. LHS 采样散点图
    axes[0, 1].scatter(lhs_points[:, 0], lhs_points[:, 1], s=35)
    axes[0, 1].set_title("LHS Sampling (100 points)")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_aspect("equal")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 最近邻距离分布：笛卡尔积
    axes[1, 0].hist(cart_nn, bins=15, edgecolor="black")
    axes[1, 0].set_title("Nearest Neighbor Distance - Cartesian")
    axes[1, 0].set_xlabel("Distance")
    axes[1, 0].set_ylabel("Count")

    # 4. 最近邻距离分布：LHS
    axes[1, 1].hist(lhs_nn, bins=15, edgecolor="black")
    axes[1, 1].set_title("Nearest Neighbor Distance - LHS")
    axes[1, 1].set_xlabel("Distance")
    axes[1, 1].set_ylabel("Count")

    plt.tight_layout()
    plt.show()
    fig.savefig("sampling_comparison.png", dpi=300)


def main():
    cart_points = cartesian_grid_sampling(n_per_dim=10)
    lhs_points = lhs_sampling_2d(n_samples=100, seed=42)

    print_metrics("Cartesian Grid Sampling", cart_points)
    print_metrics("LHS Sampling", lhs_points)

    plot_comparison(cart_points, lhs_points)


if __name__ == "__main__":
    main()
