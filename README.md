# 双目三频四步结构光离线测量系统

当前 `refraction` 分支用于透玻璃横竖双相位重建，标定 XML 必须包含有效的 `Glass` 组。每侧输入 24 张 BMP 或 6 张浮点包裹相位 TIFF，均先 Y 后 X。默认使用折射三阶段，界面也可选择一阶雅可比。

Qt Widgets + C++17 + CUDA 的离线重建与算法诊断项目。两台相机通过条纹编码匹配，由双目几何恢复点云；支持四步 BMP 和浮点包裹相位 TIFF 输入。

## 文档入口

| 文档 | 内容 |
|---|---|
| [工程说明](docs/工程说明.md) | 样例运行、输入输出、模块调用链、后台工作流、构建与回归 |
| [算法说明](docs/算法说明.md) | 重建全链路、公式、选型、默认参数与实拍对照 |

## 当前能力

- 双相位使用投影 X/Y 网格；测量页与开发者页可选择四种细化方法，并配置双向检查、LM和编码噪声权重。
- 标定文件必须含透玻璃折射组，三角化使用折射光线求交。详见[透玻璃折射重建](docs/透玻璃折射重建.md)。
- 离线测量的「优化」预设启用 Sym4 SWT，分解 5 层，强度 3.0，X/Y 投影坐标匹配半径均为 3.5 px。
- 左右独立 ROI、坐标 LUT、GPU 三角化与 ROR。读图、解算、点云准备与 PCD 导出由后台执行。
- 开发者页提供相位与C/S诊断、FFT、局部点云残差、SWT自动调参。
- 点云拼接页按编号读取点云文件和位姿矩阵，支持可选 ICP 精拼和共同覆盖区重采样，输出一个 PLY。

## 开始使用

本分支验证产物位于 `build/vscode/Debug/app/structure_light.exe`。重新构建时按[工程说明](docs/工程说明.md#5-构建)配置 Qt、OpenCV、CUDA 和 PCL/VTK。

数据根目录包含 `L/` 和 `R/`。当前基线使用 `../dataset/A/patterns_refraction-常温` 和 `../dataset/A/calibrate/glass_cal_JT.xml`，X/Y 周期均为 24/26/28。核对先 Y 后 X 的输入顺序，加载标定并建立 LUT，再以关闭 SWT 的结果作基线。

标定 XML 的 `opencv_storage` 可包含 `ImageRois`，与 `Glass` 同级。叶片图像目录的 `patterns_refraction-常温` 对应 `ambient`，数字温度对应 `t250`、`t500` 等。每项用 `L`、`R` 保存两台相机的 `[x, y, 宽, 高]`，单位为原图像素。可选的 `station` 用于核对 `dataset` 下的站点。未选标定时，叶片数据会预读本站的 `calibrate/glass_cal_JT.xml` 来显示 ROI。选择标定后以该文件为准。缺少对应字段时，仍可手动框选或使用自动 ROI。

离线回归工具为 `build/vscode/Debug/harness/offline_reconstruction_test.exe <dataDir> <calibration.xml> 1`。设置 `HARNESS_CHECK_REFRACTION_CONTRACT=1` 可额外验证关闭折射、单相位及一阶极线细化均被拒绝。

方法定义、参数单位与手动对比步骤见[折射亚像素方法与参数](docs/折射亚像素方法与参数.md)。

## 点云拼接

在左侧选「点云拼接」，选择一个含编号点云的文件夹。程序读取该目录顶层的所有 `.ply` 和 `.pcd`，按离线测量图片的数字编号规则排序，例如 `01.ply → 02.ply → 03.ply`。建议同一批使用等宽编号。输入接受仅含顶点的 ASCII PLY、项目格式的小端二进制 PLY，以及 XYZ float32 的 ASCII 或二进制 PCD。拼接结果保存 XYZ 坐标。

「变换矩阵」留空时，程序读取批处理根目录的共用 `poses.json` 或输入目录中的 `poses.json`。也可以单独选择 JSON 文件。将 `transforms` 按读取顺序填写，每项 `file` 要与实际完整文件名一致。

```json
{
  "schema_version": 1,
  "units": "mm",
  "reference_cloud": "01.ply",
  "transforms": [
    {"file": "01.ply", "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
    {"file": "02.ply", "matrix": [[1, 0, 0, 12], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
  ]
}
```

`matrix` 为当前文件坐标系到 `reference_cloud` 坐标系的 4×4 刚体矩阵，使用列向量公式 `p_ref = R @ p_file + t`。平移在最后一列，末行为 `[0, 0, 0, 1]`，参考点云填单位矩阵。若原始变换是 03→02 和 02→01，应先按 `T_02_to_01 @ T_03_to_02` 算出 03→01，再写到第 3 项。离线测量导出的点仍在各站左矫正坐标系，使用物理左相机站间标定时，应将原矩阵右乘该视角的 `R1.T` 齐次变换。

填写一个「输出 PLY」路径后点击「执行点云拼接」。保存对话框默认建议在输入目录中保存为 `fused.ply`。再次拼接时，会自动跳过本程序生成且未列在 `poses.json` 中的结果文件。已存在的输出文件需要换一个名称。空点云会在结果里列出，至少两份有效点云才能继续。勾选 ICP 时，程序固定参考点云，对重叠区尝试限幅精配，仅应用通过验收的修正。参考文件为空时按矩阵对齐到其坐标系，跳过 ICP。默认以 1 mm 体素重采样多视角共同覆盖的区域，单视角覆盖区域保留原有采样。程序输出一个拼接 PLY，可直接预览。点云读取和拼接在 C++ 后台线程执行。

## 批量重建各温度点云

启用 `STRUCTURE_LIGHT_BUILD_HARNESS=ON` 后可构建 `reconstruct_temperature_clouds`。在 Qt、OpenCV 和 CUDA 运行库已加入 PATH 的终端执行下列命令，输出目录应尚未存在。

```powershell
& ./build/vscode/Debug/harness/reconstruct_temperature_clouds.exe --roi-file ./testcodes/dataset_fixed_roi.json ../dataset ../dataset/点云_对称三角化_固定ROI_扩大20 ../dataset/点云_对称三角化_固定ROI/poses.json
```

批处理和离线测量页调用同一个 C++/CUDA 重建器。批处理使用折射三阶段的默认值，按常温、250、500、750、1000 ℃ 重建各站。`--roi-file` 为每台相机指定原图像素矩形 `[x, y, 宽, 高]`，支持按温度分别设置，也支持全部工况共用。使用文件中的矩形时关闭自动 ROI。`--full-frame` 则直接计算整图。各工况目录的 `01/02/03.pcd` 分别对应 A/B/C，保存前撤销输出的左矫正旋转，恢复到各站的物理左相机坐标系。指定可选的位姿文件后，所有工况共用输出根目录的一份 `poses.json`。根目录的 `run.json` 记录当前工况和站点、启动时间、生效参数、左右计算区域和点数。

`--overwrite` 允许原地更新批处理生成的 PCD 和运行记录。`--no-gates` 关闭自动 ROI、级次一致性检查、外差残差筛选、近似平行射线筛选及输出深度上限，使用双相位全局最近邻进行粗匹配。可以同时指定 `--roi-file`。有限相位插值和有效的折射几何是重建三维点的必要条件。

离线测量载入「优化」预设后，原生 C/S 的 Sym4 五层 SWT 强度为 3.0。开发者测试和批处理的初始强度为 2.5。外差残差上限为 0.25 rad。各站批处理结果保存在各自的物理左相机坐标系。
