# python-6dof-robot-arm

Zenn本『**Pythonではじめる6軸ロボットアーム入門**』のサンプルコード集です。
6軸ロボットアームの運動学（順運動学・逆運動学・軌道生成・特異点対応・3次元RRT経路生成）を、
NumPy と Matplotlib だけで一から実装して学びます。

> このリポジトリは「読んで・動かして学ぶ教材」です。汎用ライブラリとしての設計よりも、
> **初学者にとっての読みやすさ・追いやすさ**を優先しています。

## 動作環境

| ソフトウェア | バージョン |
| --- | --- |
| Python | 3.10.9 |
| NumPy | 1.23.5 |
| Matplotlib | 3.7.0 |
| python-fcl | （`part10_rrt_fcl` と `part9_singularity` の干渉判定で使用） |

```bash
pip install numpy==1.23.5 matplotlib==3.7.0 python-fcl
```

`python-fcl`（Flexible Collision Library：物体どうしの干渉＝衝突を判定するライブラリ）は
RRT 経路生成のパートでのみ必要です。それ以外は NumPy と Matplotlib だけで動きます。

## 実行方法

各 `partN_xxx/` は**自己完結した実行単位**です。フラットなモジュール名で相互importするため、
**必ずそのディレクトリ内に `cd` してから**実行してください。

```bash
cd part5_forward_kinematics
python main.py          # 同じディレクトリに png / gif を生成します
```

> ⚠️ `orientation_interp_compare` だけはエントリポイントが `main.py` ではなく **`compare.py`** です。
>
> ```bash
> cd orientation_interp_compare
> python compare.py
> ```

## ディレクトリ構成

| ディレクトリ | テーマ | 生成物 |
| --- | --- | --- |
| `part5_forward_kinematics` | 順運動学（関節角度 → 手先の位置・姿勢） | `plot_6dof_forward_kinematics.png` |
| `part6_inverse_kinematics_analytic` | 解析的逆運動学（位置・姿勢 → 関節角度を数式で解く） | `plot_6dof_inverse_kinematics.png` |
| `part7_diff_inverse_kinematics` | 微分逆運動学（ヤコビ行列 ＋ レーベンバーグ・マルカート法） | `jacobian_robot_pos_anime.gif` |
| `part8_orientation_trajectory` | 姿勢の軌道生成（1軸回転法・SLERP） | `orientation_trajectory_anime.gif` |
| `part9_singularity` | 特異点対応（行列式の破綻をLM法で回避） | `singularity_robot_anime.gif` |
| `part10_rrt_fcl` | 3次元RRT経路生成（干渉判定つき） | `rrt_robot_joint_anime.gif` ほか |
| `orientation_interp_compare` | オイラー角補間とSLERP補間の滑らかさ比較 | `orientation_smoothness_compare.png` |

各パートの典型的なモジュール分割は次のとおりです。

- `constant.py` … 全モジュール共有の定数（次元数、補間種別など）
- `robot.py` … ロボットクラス（順運動学・逆運動学・ヤコビ行列などをパートが進むごとに拡張）
- `rotation.py` … 回転行列・クォータニオン（quaternion：回転を4つの数で表す表現）を扱うクラス
- `environment.py` … 干渉判定の環境（`part10_rrt_fcl` のみ。python-fcl を使用）
- `rrt.py` … RRT（Rapidly-exploring Random Trees：ランダムに木を広げて経路を探索するアルゴリズム）
- `animation.py` … Matplotlib アニメーション作成クラス（gif 出力）
- `main.py` … エントリポイント（`if __name__ == "__main__": main()`）

## コメント・記述について

コード中のコメント・docstring はすべて日本語です。専門用語が出てきた箇所には、
初学者でもわかるように短い注釈を添えています。

## 関連

- 📘 Zenn本『Pythonではじめる6軸ロボットアーム入門』（本リポジトリの解説）
- 📗 前作『Pythonではじめる2軸ロボットアーム入門』（2軸の基礎から学べます）

<!-- 公開時メモ: 上記2点の Zenn URL を発行後に追記する -->
