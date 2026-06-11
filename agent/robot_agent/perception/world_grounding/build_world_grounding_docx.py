from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "world_grounding模块说明文档.docx"


BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
LIGHT_GRAY = "F2F4F7"
BORDER = "C9D3DF"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_borders(table, color: str = BORDER) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_table_width(table, widths_dxa: list[int]) -> None:
    table.autofit = False
    for row in table.rows:
        for cell, width in zip(row.cells, widths_dxa):
            set_cell_width(cell, width)

    tbl = table._tbl
    grid = tbl.tblGrid
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        tbl.insert(0, grid)
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)


def style_table(table, widths_dxa: list[int]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    set_table_width(table, widths_dxa)
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.line_spacing = 1.1
                for run in paragraph.runs:
                    run.font.size = Pt(9)
            if row_idx == 0:
                set_cell_shading(cell, LIGHT_GRAY)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.bold = True


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)


def add_code_block(doc: Document, code: str) -> None:
    for line in code.strip("\n").splitlines():
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run(line)
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(30, 30, 30)


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    title = styles["Title"]
    title.font.name = "Calibri"
    title._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    title.font.size = Pt(22)
    title.font.bold = True
    title.font.color.rgb = RGBColor(11, 37, 69)
    title.paragraph_format.space_after = Pt(10)

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    for name in ["List Bullet", "List Number"]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(11)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.167


def build_doc() -> None:
    doc = Document()
    configure_styles(doc)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title.add_run("World Grounding 模块说明文档")

    subtitle = doc.add_paragraph()
    subtitle.add_run("适用项目：具身智能教育机器人研发方案").bold = True
    subtitle.add_run("\n版本：MVP 第一版代码说明")

    doc.add_heading("1. 模块定位", level=1)
    doc.add_paragraph(
        "world_grounding 模块负责把真实或模拟传感器观测转换为机器人技能运行时可消费的结构化世界状态。"
        "它位于感知层与 Embodied Skill Runtime 之间，不直接做任务规划，也不直接控制机械臂；"
        "它回答的是“场景中有什么、在哪里、是否可达、是否可抓、与机器人坐标系的关系是什么”。"
    )
    add_code_block(
        doc,
        """
RGB-D / CameraInfo / TF / 任务目标
        ↓
world_grounding
        ↓
WorldState(objects, relations, safety)
        ↓
Embodied Skill Runtime / MoveIt Executor
""",
    )

    doc.add_heading("2. 当前代码结构", level=1)
    table = doc.add_table(rows=1, cols=3)
    hdr = table.rows[0].cells
    hdr[0].text = "文件"
    hdr[1].text = "职责"
    hdr[2].text = "当前实现状态"
    rows = [
        ("schemas.py", "定义 WorldState、ObjectInstance、Pose、RGBDFrame、ObjectTemplate 等统一数据结构。", "已实现"),
        ("detectors.py", "定义检测器接口；提供 MockObjectDetector、ColorPatchDetector 和外部模型适配器。", "已实现 MVP"),
        ("pointcloud.py", "从 depth/mask/bbox 反投影点云，并计算质心、尺寸和点数。", "已实现"),
        ("pose_estimators.py", "定义 6D 位姿估计接口；提供点云质心估计和 FoundationPose 适配壳。", "已实现 MVP"),
        ("tf_utils.py", "坐标系变换接口；提供静态 TF、ROS tf2 适配壳。", "已实现基础版"),
        ("safety.py", "工作空间、可达性、可抓取、安全状态检查。", "已实现基础版"),
        ("relations.py", "推理 near、left_of、right_of、on 等空间关系。", "已实现基础版"),
        ("grounding.py", "模块主入口，串联检测、位姿、TF、安全和关系推理。", "已实现"),
        ("ros_node.py", "ROS2 集成壳子，保留 process_frame 接口。", "待真实 ROS2 接入"),
        ("world_grounding/examples/demo_world_grounding.py", "合成 RGB-D 演示脚本，验证模块可以输出 WorldState。", "已验证运行"),
    ]
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value
    style_table(table, [2100, 5040, 2220])

    doc.add_heading("3. 输入定义", level=1)
    doc.add_paragraph("模块输入分为四类：传感器输入、机器人坐标输入、任务上下文输入和物体先验输入。")
    add_bullet(doc, "传感器输入：RGB 图像、Depth 图像、CameraInfo、timestamp。")
    add_bullet(doc, "机器人坐标输入：camera_frame、base_link/world、TF 变换。")
    add_bullet(doc, "任务上下文输入：例如 usage profile 中的 object name、alias、桌面左侧容器等 target_queries。")
    add_bullet(doc, "物体先验输入：ObjectTemplate，包括点云/模型路径、可执行 skills 和场景 roles。")
    add_code_block(
        doc,
        """
RGBDFrame(
    rgb=rgb_image,
    depth=depth_image,
    camera_info=CameraInfo(...),
    timestamp=time()
)
""",
    )

    doc.add_heading("4. 输出定义", level=1)
    doc.add_paragraph(
        "模块输出统一为 WorldState。上层模块不需要关心底层检测模型或位姿模型的具体格式，只消费标准化后的对象、关系和安全状态。"
    )
    add_code_block(
        doc,
        """
WorldState(
    scene_id="scene_xxx",
    frame_id="base_link",
    objects=[ObjectInstance(...)]
    relations=[SpatialRelation(...)]
    safety=SafetyState(...)
)
""",
    )
    add_bullet(doc, "objects：包含 object id、语义标签、置信度、6D pose、2D/3D bbox、可抓取状态、skills 和 roles。")
    add_bullet(doc, "relations：包含对象间的 near、left_of、right_of、on 等空间关系。")
    add_bullet(doc, "safety：包含是否在工作空间内、粗粒度碰撞风险和说明信息。")

    doc.add_heading("5. 算法流程", level=1)
    steps = [
        "接收同步 RGB-D 帧和目标查询。",
        "通过 ObjectDetector 生成 Detection 列表。",
        "根据 detection 的 bbox/mask 从 depth 中提取目标点云。",
        "通过 PoseEstimator 估计相机坐标系下的目标位姿。",
        "通过 FrameTransformer 将位姿转换到 base_link 或 world 坐标系。",
        "结合 ObjectTemplate 写入可执行 skills 和场景 roles。",
        "通过 SafetyChecker 判断 reachable、graspable 和工作空间安全状态。",
        "通过 RelationInferer 推理空间关系。",
        "输出结构化 WorldState 给 Skill Runtime。"
    ]
    for step in steps:
        p = doc.add_paragraph(style="List Number")
        p.add_run(step)

    doc.add_heading("6. 当前 MVP 能力边界", level=1)
    add_bullet(doc, "当前 demo 已验证 Detection → 点云 → 粗位姿 → TF → 安全检查 → WorldState 的完整软件链路。")
    add_bullet(doc, "默认检测器是 MockObjectDetector，适合先跑通任务闭环，不代表真实视觉识别能力。")
    add_bullet(doc, "默认位姿估计是点云质心估计，姿态暂用单位四元数；精确 6D pose 需要接 FoundationPose。")
    add_bullet(doc, "tf_utils 中的 StaticFrameTransformer 目前只做基础静态平移；真实机器人建议使用 ROS tf2。")
    add_bullet(doc, "ros_node.py 是集成壳子，尚未订阅真实相机话题、TF 话题或发布自定义 ROS 消息。")

    doc.add_heading("7. Demo 运行方式", level=1)
    doc.add_paragraph("在项目根目录下运行：")
    add_code_block(
        doc,
        """
python world_grounding/examples/demo_world_grounding.py
""",
    )
    doc.add_paragraph("期望输出为一份 JSON 格式的 WorldState，其中包含 usage profile 目标物体的 base_link 位姿、bbox、可达状态、可抓取状态和安全状态。")

    doc.add_heading("8. 后续工程化建议", level=1)
    add_bullet(doc, "接入真实开放词汇检测器，例如 GroundingDINO、OWL-ViT，或固定类别 YOLO。")
    add_bullet(doc, "接入 FoundationPose，并将 ObjectTemplate 中的 mesh/point cloud 路径作为模型先验。")
    add_bullet(doc, "补全 ROS2 节点：订阅 RGB、Depth、CameraInfo、TF，发布 WorldState JSON 或自定义消息。")
    add_bullet(doc, "为 WorldState 增加 JSON Schema 和 validator，方便与 planner 和 runtime 对接。")
    add_bullet(doc, "增加 pytest 单元测试，覆盖 bbox 点云提取、坐标变换、安全判断、关系推理和主流程。")
    add_bullet(doc, "将真实机器人工作空间、夹爪开口、桌面高度、安全围栏写入配置文件。")

    doc.add_heading("9. 与最小场景闭环的关系", level=1)
    doc.add_paragraph(
        "在“语言指令 → 识别目标 → 移动 → 抓取物体 → 放到指定位置 → 记录全过程数据”的最小闭环中，"
        "world_grounding 主要承担“识别目标”和“把目标落到机器人坐标系”的职责。"
        "它的输出应被 Embodied Skill Runtime 用于选择对象技能模板、完成坐标变换、生成 MoveIt 可执行的目标位姿。"
    )

    doc.add_section(WD_SECTION.CONTINUOUS)
    footer = doc.sections[-1].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("World Grounding 模块说明")
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.save(OUT)


if __name__ == "__main__":
    build_doc()
    print(OUT)
