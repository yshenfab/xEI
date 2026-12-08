# Offline object modeling

本模块只提供两条物体建模 pipeline，并把结果统一成可交给 FoundationPose 和机器人资产库的
毫米制模型：

| Pipeline | 输入 | 适用对象 | 核心后端 |
| --- | --- | --- | --- |
| Object Capture | iPhone 视频/照片 | 普通不透明、纹理足够、没有现成模板的物体 | Apple RealityKit Object Capture |
| Transparent vessel | 标定垫上的一至三张照片＋人工外轮廓 | 常见透明/规则实验器皿 | OpenCV 标定与轮廓测量＋NumPy 参数化几何 |

两条 pipeline 输出相同的核心资产名、单位和坐标约定。模块入口：

```bash
python3 -m perception.offline_object_modeling --help
```

## 先判断是否需要建模

| 对象类型 | 建模与运行时感知策略 |
| --- | --- |
| 可移动的不透明物体 | 没有可靠 CAD 时使用 Object Capture；运行时由 YOLOE 根据 Planner 名称和建模关键帧生成 mask，再由 FoundationPose 配合 RGB-D 与 mesh 估计 6D 位姿。 |
| 可移动的透明/规则器皿 | 使用透明物体 pipeline。轮廓必须由用户手工标记，系统不生成、推荐或预填自动轮廓。 |
| 固定夹具、固定试管架、固定设备 | 优先标定一次相对 `table_frame` 或 `robot_base` 的固定变换，运行时复用静态位姿并用视觉做偏移检查。Mesh 只用于碰撞、可视化或复核，不应把每周期 FoundationPose 跟踪当成主要定位方式。 |
| 临时固定但可能被人移动的物体 | 按不可移动物体完成一次位姿采集；一旦发生移动，重新标定或重新检测后再更新固定变换。 |

`usage_profile.yaml` 保存对象名称、roles、skills、Mesh/点云路径和任务几何，
不应默认保存普通物体的实时检测 pose。固定安装几何应进入标定或静态 TF
体系。`fixture`、`surface`、`place_target`、`tube_holder` 等被动角色不能替代
固定坐标标定；`movable` 角色才表示 planner 可以抓取或移动该对象。

## 统一输出契约

```text
object_mesh.ply                         毫米制主 Mesh
object_collision.ply                    简化碰撞 Mesh
object_clean.ply                        表面点云
object_registration.ply                 带法线的配准采样点
object_frame.json                       Mesh 到 FoundationPose 的坐标变换
object_mesh_foundationpose_preview.ply  Object Capture 专用的坐标变换检查模型
object.json                             类别、尺寸、任务几何和资产索引
report.json                             完整质量报告和自动安装门
```

规范坐标系为右手系，支撑面中心是原点，`+Z` 向上；所有长度和 Mesh 坐标均为毫米。
只有 `report.json` 中 `automatic_install_allowed=true` 的模型才允许自动入库。

建模输出统一写在仓库根目录的 `outputs/` 下，不与原始照片、视频和人工轮廓混放：

```text
outputs/object_capture/<object_name>/       不透明物体
outputs/parametric/transparent/<name>/      透明/规则物体
```

FoundationPose 服务直接使用 `object_mesh.ply`。部署时还必须复制相邻的
`object_frame.json`，或在服务对象条目中显式设置 `mesh_transform_path`。
`object_registration.ply` 是带法线的稠密采样点，适合点云配准和诊断，但不替代
FoundationPose 所需的 CAD Mesh。

## Pipeline 1：Apple Object Capture

### 环境

- Apple Silicon Mac
- 完整 Xcode
- Python 3、NumPy、OpenCV（包含 ArUco/AprilTag）

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
python3 -m perception.offline_object_modeling check --backend object-capture
```

使用以下标准 A4 建模垫之一，按 A4、100% 比例打印并关闭“适合页面”：

```text
modeling_mat/modeling_mat_a4_dark.pdf
modeling_mat/modeling_mat_a4_dark_manifest.json
modeling_mat/modeling_mat_a4_light.pdf
modeling_mat/modeling_mat_a4_light_manifest.json
```

### 运行

```bash
python3 -m perception.offline_object_modeling reconstruct-object-capture \
  --video /path/to/object.mov \
  --photos-dir /path/to/optional_photos \
  --mat-manifest perception/offline_object_modeling/modeling_mat/modeling_mat_a4_dark_manifest.json \
  --object-name object_name \
  --output-dir outputs/object_capture/object_name \
  --detail full \
  --overwrite
```

流程：

```text
视频/照片
  -> 清晰度、亮度和重复帧过滤
  -> AprilTag 相机标定与姿态覆盖选帧
  -> Object Capture 无掩膜基线
  -> 可选 Apple 自动 object masking 候选
  -> AprilTag 毫米尺度、垫子坐标系和物体区域裁剪
  -> 候选 Mesh 重投影与质量选择
  -> 可信底部补面、局部清理、统一绕序和法线
  -> 统一输出契约
```

`--object-masking off` 只运行基线；`--prepare-only` 只准备 Object Capture 输入图片。
Object Capture 额外输出纹理 OBJ、候选比较报告和后处理报告。

## Pipeline 2：透明实验器皿

这一 pipeline 从人工标注轮廓测得模板尺寸，再由确定性 NumPy 几何内核生成外表面 Mesh。它不训练模型，
不需要 CUDA。壁厚、不可见内腔和装配公差不会从普通 RGB 中可靠恢复，应使用模板默认值、
或 `object.json` 中的任务几何补充。

### 支持的模板

```bash
python3 -m perception.offline_object_modeling list-parametric-templates
python3 -m perception.offline_object_modeling list-parametric-templates \
  --template handled_beaker
```

```text
beaker                  烧杯
handled_beaker          带柄烧杯/量杯
test_tube               试管
centrifuge_tube         锥底离心管
erlenmeyer_flask        锥形瓶
round_bottom_flask      圆底烧瓶
flat_bottom_flask       平底烧瓶
volumetric_flask        容量瓶
graduated_cylinder      量筒
reagent_bottle          试剂瓶
vial                    样品瓶/西林瓶
petri_dish              培养皿及可选皿盖
cuvette                 比色皿
funnel                  漏斗
separatory_funnel       分液漏斗及旋塞
pipette                 移液管/滴管
burette                 滴定管及旋塞
glass_rod               玻璃棒
```

### 一至三视图、人工标注轮廓后生成

使用非周期随机纹理 A4 垫：

```text
modeling_mat/modeling_mat_a4_transparent_dark.pdf
modeling_mat/modeling_mat_a4_transparent_dark_manifest.json
modeling_mat/modeling_mat_a4_transparent_light.pdf
modeling_mat/modeling_mat_a4_transparent_light_manifest.json
```

用哑光纸按 A4、100% 比例打印两份同一深色透明标定垫。一份平铺在
水平桌面，另一份竖直贴在桌后的墙面且下边缘贴住桌面。相同 Tag
同时出现在一张照片时，标定器会按单平面几何一致性选择一组；侧视时应让
竖直垫占据主要画面。

拍摄要求：

1. 相机可以手持且视角任意，但同一批照片必须保持相同镜头、分辨率和
   原始裁切；关闭自动微距切换、数码变焦，避免拍后裁剪。
2. 默认建议每个物体拍摄俯视、正视、侧视三张照片；只提供其中一张或
   两张也可以建模，不需要拍摄空标定垫背景。
3. 俯视图使用水平标定垫；正视和侧视使用竖直标定垫。
4. 侧视时物体底部位于桌面、主体尽量靠近竖直标定垫。照片中出现部分桌面是正常的。
5. JPEG、PNG、TIFF、BMP、HEIC/HEIF 均可输入；HEIC 在 macOS 上通过
   系统解码器导入为高质量 JPEG。

先生成一个采集规格：

```bash
python3 -m perception.offline_object_modeling create-assisted-spec \
  --template handled_beaker \
  --mat-manifest perception/offline_object_modeling/modeling_mat/modeling_mat_a4_transparent_dark_manifest.json \
  --object-name object_name \
  --output /path/to/capture.json
```

所有模板生成的规格默认包含 `top`、`front`、`side` 三个推荐视图。把
规格中的图片路径改为实拍照片；未拍摄的视图可从 `views` 数组中删除。
系统接受一至三个互不重复的视图。缺少视图时，无法从照片测得的尺寸沿用
模板默认值，并在质量报告中标记 `unmeasured_template_core_fields`，但仍
继续生成 mesh。
没有相机模型时，侧视仍可用旧的显式距离方式进行降级透视修正：

```json
{
  "id": "front",
  "role": "front",
  "image": "front.heic",
  "perspective": {
    "camera_distance_mm": 1800.0,
    "object_touches_mat": true
  }
}
```

`camera_distance_mm` 是相机光心到墙面标定垫的距离，也可直接设置
`object_plane_offset_mm`。推荐流程不需要人工填写距离，而是从照片内参和
Tag PnP 自动恢复相机位置。

准备并标定本次提供的一至三个视图。这个阶段不会运行轮廓识别，也不会
生成候选轮廓：

```bash
python3 -m perception.offline_object_modeling prepare-assisted-parametric \
  --spec /path/to/capture.json \
  --session-dir outputs/review/object_name \
  --overwrite
```

准备同一手机拍摄的全部会话后，联合估算镜头内参并把每张照片的 PnP 位姿
写回会话。`--session-dir` 可重复任意次数：

```bash
python3 -m perception.offline_object_modeling calibrate-assisted-camera \
  --session-dir outputs/review/object_a \
  --session-dir outputs/review/object_b \
  --output outputs/review/camera_calibration_estimated.json
```

现有普通手机照片通常没有保存完整内参。该命令使用 EXIF 的 35 mm 等效
视场作为焦距先验，以 Tag 角点逐张求位姿并验证误差；报告会明确标为
`estimated_not_factory_calibrated`。不同镜头或分辨率自动分组，样本不足的
镜头组会触发质量警告。构建时先用射线—平面求交获得各视图的初始姿态和
尺寸，再进入多视图联合三维轮廓拟合。所有照片共享同一组模板尺寸，但每张
照片单独优化物体相对标定垫的位置和朝向，因此允许用户在俯视、正视和侧视
之间重新摆放物体。求解器把三维模板通过各照片自己的内参和 Tag PnP 位姿
重新投影到原图，以对称轮廓距离和 silhouette IoU 优化尺寸；水平横放、
水平直立、竖直垫前摆放分别使用相应的接触约束固定绝对尺度。

打开仅绑定本机的手工轮廓标注窗口：

```bash
python3 -m perception.offline_object_modeling review-assisted-parametric \
  --session-dir outputs/review/object_name \
  --output-dir outputs/parametric/object_name \
  --overwrite
```

浏览器页面默认是 `http://127.0.0.1:8765`。窗口会提示用户依次沿已上传
照片中的物体最外边界逐点标记。系统不会生成、推荐或预填自动轮廓。用户可以
拖动、增加或删除轮廓点，也可以新建 `body_outer`、`handle_outer`、
`handle_inner`、`tube_outer`、`collar_outer`、`bulb_outer` 等语义轮廓。
浏览器缩放只影响显示；保存的始终是原始照片像素坐标和源图 SHA-256。
所有已上传照片全部确认后窗口自动结束，系统立即计算尺寸并把 mesh 写入
`--output-dir`。

尺寸计算不会直接使用带折线尖角的像素多边形。系统先在毫米坐标中对已确认
轮廓做稠密重采样和轻度闭合平滑，同时保持原轮廓中心与主轴跨度，避免平滑
造成尺寸收缩；人工标注控制点本身不被改写。每个轮廓的平滑参数和结果记录在
构建报告的 `contour_smoothing` 中。

如需在已完成标注的会话上单独重新计算，可以运行：

```bash
python3 -m perception.offline_object_modeling build-assisted-parametric \
  --session-dir outputs/review/object_name \
  --output-dir outputs/parametric/object_name \
  --overwrite
```

会话目录保留已上传视图的原图副本和 `session.json`。构建报告逐字段记录
`dimension_sources`，并在 `measurement.joint_fit` 中记录共享尺寸字段、
每视图独立物体姿态、silhouette IoU、边界残差和优化前后目标值。核心尺寸
仍使用模板示例默认值、联合轮廓残差过大、标定重投影误差过大或模型网格
质量异常时，禁止自动安装。

### 当前 8 个透明物体调试模型

当前实验室照片和人工轮廓保存在：

```text
perception/offline_object_modeling/object_resource/transparent/
perception/offline_object_modeling/object_resource/transparent/labelled_outline/<name>/session.json
```

已确认轮廓可直接重复生成，不需要再次弹出标注窗口：

```bash
base=perception/offline_object_modeling/object_resource/transparent/labelled_outline
out=perception/offline_object_modeling/object_resource/transparent/mesh
for name in amber_vial amber_vial_cap beaker dropper dropper_bottle handled_beaker stopper test_tube; do
  python3 -m perception.offline_object_modeling build-assisted-parametric \
    --session-dir "$base/$name" \
    --output-dir "$out/$name" \
    --registration-points 20000 \
    --overwrite
done
```

| 目录名 | 物体 | 模板 | 当前质量门 |
| --- | --- | --- | --- |
| `amber_vial` | 棕色样品瓶 | `vial` | pass |
| `amber_vial_cap` | 棕色样品瓶盖 | `screw_cap` | pass |
| `beaker` | 不带柄烧杯 | `beaker` | pass |
| `dropper` | 胶头滴管 | `rubber_bulb_dropper` | warning：单视图联合轮廓残差 |
| `dropper_bottle` | 胶头滴管配套样品瓶 | `reagent_bottle` | warning：相机位姿/Tag 单应性重投影 |
| `handled_beaker` | 带柄烧杯 | `handled_beaker` | warning：内参样本稀疏、部分模板字段未实测 |
| `stopper` | 试管塞 | `stopper` | pass |
| `test_tube` | 试管 | `test_tube` | pass |

`warning` 模型可以留在 `outputs/` 中做 FoundationPose 调试，但不得自动写入
正式资产库。检查轮廓、尺寸、`object_mesh.ply` 和 `report.json` 后，
只有人工明确接受风险时才可用
`install --allow-quality-warning`。

## 安装统一输出

两条 pipeline 通过质量门后使用同一个安装命令：

```bash
python3 -m perception.offline_object_modeling install \
  --model-dir outputs/parametric/object_name \
  --object-name object_name \
  --asset-root agent/assets/object_models \
  --foundationpose-root /path/to/foundationpose/mesh_root
```

对于手工轮廓建模，安装器会从审核完成的 `session.json` 自动生成并安装
`reference_frames/manifest.json` 和压缩关键帧。也可以显式传入
`--reference-session /path/to/session.json`。运行时 Planner 给出的物体名作为
YOLOE 文本提示；该 manifest 中的真实建模帧作为视觉提示，mesh 同时用于
RGB-D 尺寸筛选和 FoundationPose 位姿估计。

质量为 warning 时默认拒绝安装；只有人工检查完成后才能显式使用
`--allow-quality-warning`。

## 代码结构

```text
cli.py                       两条 pipeline 和公共命令入口
object_capture_pipeline.py   Object Capture 编排
object_capture_helper.swift  RealityKit/Object Capture 原生助手
parametric_pipeline.py       参数化输出编排
assisted_parametric.py       一至三视图会话、手工轮廓初始测量与辅助建模
joint_silhouette.py          共享尺寸、逐视图独立姿态的三维轮廓反投影拟合
contour_review.py            localhost 手工轮廓标注窗口
parametric_templates.py      器皿模板和任务几何
parametric_geometry.py       确定性几何构造
mat_alignment.py            AprilTag 标定和毫米坐标
mesh_reprojection.py        Object Capture 重投影评分
mesh_utils.py / ply_utils.py Mesh 与点云 I/O、清理和质量统计
video_frames.py              视频抽帧和图像质量过滤
installer.py                 统一质量门与资产安装
reference_frames.py          建模关键帧与 YOLOE 视觉提示 manifest
generate_modeling_mat.py     可打印建模垫生成器
```

`object_resource/transparent` 保存实拍照片、`labelled_outline/*/session.json`、
卡尺参考尺寸和当前调试 Mesh；
`object_resource/non-transparent` 只保存 Object Capture 的实拍视频或照片。建模
输出应写到模块目录之外的 `outputs/`，不要混入原始资源目录。

## 测试

```bash
PYTHONPATH=.:perception python3 -m pytest -q \
  perception/offline_object_modeling/tests
```
