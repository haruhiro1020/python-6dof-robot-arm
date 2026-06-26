# 姿勢補間の「滑らかさ」比較：オイラー角の線形補間 vs クォータニオンのSLERP
#
# 同じ始点・終点姿勢を，2つの方法（別ファイルの euler_interpolation / slerp_interpolation）で補間し，
# 「隣り合うステップ間の回転角度（＝回転の速さ。角速度に相当）」を比べる。
#   - 速さが一定（ばらつきが小さい）ほど滑らか
#   - SLERPは原理上ずっと一定。オイラー角の線形補間はジンバルロック付近で速さがガタつく
# 結果は数値（標準偏差など）の表示と，グラフ画像 orientation_smoothness_compare.png で確認する。

# ライブラリの読み込み
import numpy as np
import matplotlib.pyplot as plt

# 自作モジュールの読み込み（SLERPとオイラー角は別ファイルに分けてある）
from euler_interpolation import euler_interpolate
from slerp_interpolation import slerp_interpolate


# 補間の分割数（ステップ数）
N_DIVIDED = 60
# 出力するグラフ画像のファイル名
FILE_NAME_FIGURE = "orientation_smoothness_compare.png"


def relative_angle(rot0: np.ndarray, rot1: np.ndarray) -> float:
    """
    2つの回転行列がなす回転角度（向きをどれだけ変えたか）を計算

    パラメータ
        rot0: 回転行列1 (3 * 3行列)
        rot1: 回転行列2 (3 * 3行列)

    戻り値
        angle: 2姿勢のなす回転角度 [rad]
    """
    # 相対回転 R = rot0^T * rot1 の回転角は trace から求まる（trace(R) = 1 + 2cosθ）
    relative_rot = np.dot(rot0.T, rot1)
    cos_angle = (np.trace(relative_rot) - 1) / 2
    # 数値誤差で範囲外になることがあるので-1〜1に丸める
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.arccos(cos_angle)

    return angle


def step_angles(rotations: list) -> np.ndarray:
    """
    回転行列列から，隣り合うステップ間の回転角度（回転の速さ）の列を作成

    パラメータ
        rotations: 各ステップの回転行列のリスト

    戻り値
        angles: 各ステップ間の回転角度 [rad]
    """
    angles = [relative_angle(rotations[i], rotations[i + 1]) for i in range(len(rotations) - 1)]

    return np.array(angles)


def print_metrics(case_name: str, method_name: str, angles: np.ndarray) -> None:
    """
    滑らかさの指標（回転の速さの平均・標準偏差・最大・合計）を表示

    パラメータ
        case_name: ケース名
        method_name: 補間方法の名前
        angles: 各ステップ間の回転角度 [rad]
    """
    # 速さのばらつき（標準偏差）が小さいほど滑らか。合計は実際にたどった回転量（短いほど無駄がない）
    print(f"  [{method_name:5s}] "
          f"速さ平均={np.mean(angles):.5f} rad  "
          f"ばらつき(標準偏差)={np.std(angles):.5f} rad  "
          f"速さ最大={np.max(angles):.5f} rad  "
          f"総回転量={np.sum(angles):.5f} rad")


def main() -> None:
    """
    メイン処理
    """
    # 比較するケース（始点・終点のZ-Y-Xオイラー角）。角度はラジアンに直して渡す
    # ケース1：ピッチ（Y）が90°付近＝ジンバルロックを通る。3軸とも同時に動くため，
    #          オイラー角の線形補間は回転の速さがガタつき，余計に遠回りする（差が大きく出る）
    # ケース2：素直な姿勢変化。ジンバルロックから離れている
    cases = [
        ("case1: near gimbal lock (pitch 89->0 deg)",
         np.deg2rad(np.array([  0.0, 89.0,  0.0])),
         np.deg2rad(np.array([ 90.0,  0.0, 90.0]))),
        ("case2: normal orientation change",
         np.deg2rad(np.array([  0.0,  0.0,  0.0])),
         np.deg2rad(np.array([ 60.0, 30.0, 45.0]))),
    ]

    # グラフは縦に2段（ケースごと）
    fig, axes = plt.subplots(len(cases), 1, figsize=(9, 8))
    # 補間ステップの割合（横軸）
    t_axis = np.arange(N_DIVIDED) / N_DIVIDED

    for ax, (case_name, start_euler, end_euler) in zip(axes, cases):
        # 同じ始点・終点を2つの方法で補間する
        euler_rotations = euler_interpolate(start_euler, end_euler, N_DIVIDED)
        slerp_rotations = slerp_interpolate(start_euler, end_euler, N_DIVIDED)

        euler_angles = step_angles(euler_rotations)
        slerp_angles = step_angles(slerp_rotations)

        # 数値の表示
        print(case_name)
        print_metrics(case_name, "Euler", euler_angles)
        print_metrics(case_name, "SLERP", slerp_angles)
        print()

        # グラフ（各ステップの回転の速さ）。日本語フォント不足で文字化けしないよう軸ラベルは英語
        ax.plot(t_axis, euler_angles, label="Euler (linear)", color="tab:orange", marker="o", markersize=3)
        ax.plot(t_axis, slerp_angles, label="SLERP (quaternion)", color="tab:blue", marker="o", markersize=3)
        ax.set_title(case_name)
        ax.set_xlabel("interpolation ratio t")
        ax.set_ylabel("step rotation angle [rad]\n(= rotation speed)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(FILE_NAME_FIGURE, dpi=120)
    print(f"グラフを保存しました: {FILE_NAME_FIGURE}")


if __name__ == "__main__":
    # 本ファイルがメインで呼ばれた時の処理
    main()
