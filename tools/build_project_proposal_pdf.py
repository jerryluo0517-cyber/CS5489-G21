from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "archive" / "CS5489_LanCE_Retrieval_Project_Proposal_CN.pdf"

PAGE_W, PAGE_H = A4
NAVY = colors.HexColor("#102A43")
DEEP_BLUE = colors.HexColor("#1B4965")
TEAL = colors.HexColor("#20A39E")
PALE_TEAL = colors.HexColor("#E7F5F3")
SKY = colors.HexColor("#EAF2F8")
INK = colors.HexColor("#243B53")
MUTED = colors.HexColor("#627D98")
LIGHT = colors.HexColor("#F6F8FA")
LINE = colors.HexColor("#D9E2EC")
AMBER = colors.HexColor("#F0B429")
CORAL = colors.HexColor("#D64545")
WHITE = colors.white

FONT_PATH = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
pdfmetrics.registerFont(TTFont("CJK", str(FONT_PATH)))
pdfmetrics.registerFont(TTFont("CJK-Bold", str(FONT_PATH)))


def style(
    name,
    *,
    font="CJK",
    size=9.3,
    leading=14,
    color=INK,
    align=TA_LEFT,
    before=0,
    after=0,
    left=0,
    right=0,
    first=0,
    bullet=0,
):
    return ParagraphStyle(
        name,
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=color,
        alignment=align,
        spaceBefore=before,
        spaceAfter=after,
        leftIndent=left,
        rightIndent=right,
        firstLineIndent=first,
        bulletIndent=bullet,
        wordWrap="CJK",
    )


BODY = style("Body", size=10.0, leading=16.0, after=5)
BODY_SMALL = style("BodySmall", size=9.0, leading=13.6, after=4)
BODY_TIGHT = style("BodyTight", size=9.4, leading=14.0)
LEAD = style("Lead", size=11.8, leading=19, color=DEEP_BLUE, after=8)
QUOTE = style("Quote", size=12.6, leading=20, color=NAVY, left=10, right=10)
H1 = style("H1", size=18.2, leading=24, color=NAVY, before=0, after=7)
H2 = style("H2", size=13.2, leading=18, color=DEEP_BLUE, before=12, after=5)
H3 = style("H3", size=10.8, leading=15.5, color=TEAL, before=7, after=3)
SMALL = style("Small", size=8.4, leading=11.8, color=MUTED)
CAPTION = style("Caption", size=8.4, leading=11.8, color=MUTED, align=TA_CENTER)
CODE = style("Code", font="CJK", size=8.0, leading=12.0, color=NAVY)
TABLE = style("Table", size=8.5, leading=12.5)
TABLE_SMALL = style("TableSmall", size=7.9, leading=11.7)
TABLE_HEADER = style(
    "TableHeader",
    size=8.5,
    leading=12.0,
    color=WHITE,
    align=TA_CENTER,
)
COVER_TITLE = style(
    "CoverTitle",
    size=27,
    leading=35,
    color=WHITE,
    align=TA_LEFT,
    before=10,
    after=9,
)
COVER_SUB = style(
    "CoverSub",
    size=15,
    leading=22,
    color=colors.HexColor("#D8F3F0"),
    align=TA_LEFT,
    after=20,
)
COVER_META = style(
    "CoverMeta",
    size=10,
    leading=16,
    color=colors.HexColor("#D9E2EC"),
    align=TA_LEFT,
)
BULLET = style(
    "Bullet",
    size=9.9,
    leading=15.8,
    left=15,
    first=0,
    bullet=4,
    after=3,
)


def P(text, sty=BODY):
    return Paragraph(text, sty)


def bullet(text, sty=BULLET):
    return Paragraph(text, sty, bulletText="•")


def section(number, title, subtitle=None):
    items = [
        Spacer(1, 5),
        Paragraph(
            f'<font name="Helvetica-Bold" color="#20A39E">{number:02d}</font>&nbsp;&nbsp;{title}',
            H1,
        ),
    ]
    if subtitle:
        items.append(P(subtitle, SMALL))
    items.append(
        HRFlowable(
            width="100%",
            thickness=1.1,
            color=TEAL,
            spaceBefore=1,
            spaceAfter=9,
        )
    )
    return items


def h2(title):
    return P(title, H2)


def h3(title):
    return P(title, H3)


def callout(title, body, color=TEAL, bg=PALE_TEAL):
    data = [[P(f'<font color="{color.hexval()}"><b>{title}</b></font>', TABLE), P(body, TABLE)]]
    t = Table(data, colWidths=[37 * mm, 137 * mm], hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3, color),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return KeepTogether([t, Spacer(1, 5)])


def codebox(text):
    t = Table([[P(text.replace("\n", "<br/>"), CODE)]], colWidths=[174 * mm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F4F8")),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return t


def make_table(rows, widths, *, small=False, header=True, align_center=None):
    converted = []
    cell_style = TABLE_SMALL if small else TABLE
    for r_idx, row in enumerate(rows):
        converted_row = []
        for c_idx, value in enumerate(row):
            if isinstance(value, str):
                sty = TABLE_HEADER if header and r_idx == 0 else cell_style
                if align_center and c_idx in align_center and not (header and r_idx == 0):
                    sty = ParagraphStyle(
                        f"center-{r_idx}-{c_idx}",
                        parent=sty,
                        alignment=TA_CENTER,
                    )
                converted_row.append(P(value, sty))
            else:
                converted_row.append(value)
        converted.append(converted_row)

    t = Table(
        converted,
        colWidths=widths,
        repeatRows=1 if header else 0,
        hAlign="LEFT",
        splitByRow=1,
    )
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, TEAL),
        ]
        start = 1
    else:
        start = 0
    for i in range(start, len(rows)):
        if (i - start) % 2 == 1:
            commands.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(commands))
    return t


def card_row(items):
    cells = []
    for title, value, color in items:
        cells.append(
            Table(
                [
                    [P(title, SMALL)],
                    [P(f'<font color="{color.hexval()}">{value}</font>', H2)],
                ],
                colWidths=[40 * mm],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
                        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                        ("LINEABOVE", (0, 0), (-1, 0), 3, color),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ]
                ),
            )
        )
    t = Table([cells], colWidths=[43 * mm] * len(cells), hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 1),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def draw_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 12 * mm, PAGE_W, 12 * mm, fill=1, stroke=0)
    canvas.setStrokeColor(colors.HexColor("#2B6777"))
    canvas.setLineWidth(0.8)
    canvas.circle(PAGE_W - 18 * mm, PAGE_H - 49 * mm, 38 * mm, fill=0, stroke=1)
    canvas.circle(PAGE_W - 18 * mm, PAGE_H - 49 * mm, 50 * mm, fill=0, stroke=1)
    canvas.setFillColor(colors.HexColor("#193B55"))
    canvas.roundRect(18 * mm, 18 * mm, PAGE_W - 36 * mm, 44 * mm, 4 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#D9E2EC"))
    canvas.setFont("CJK", 8)
    canvas.drawString(
        24 * mm, 49 * mm, "课程项目提案  |  2026/27 Semester A  |  City University of Hong Kong"
    )
    canvas.setFont("CJK", 7.5)
    canvas.drawString(24 * mm, 30 * mm, "最终截止：2026-12-01 23:59 HKT")
    canvas.drawRightString(PAGE_W - 24 * mm, 30 * mm, "Google Colab + CLIP + LanCE")
    canvas.restoreState()


def draw_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, PAGE_H - 13 * mm, PAGE_W - 18 * mm, PAGE_H - 13 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("CJK", 7.2)
    canvas.drawString(
        18 * mm, PAGE_H - 10.5 * mm, "CS5489 | LanCE Concept-Enhanced Image Retrieval"
    )
    canvas.drawRightString(PAGE_W - 18 * mm, PAGE_H - 10.5 * mm, "项目提案")
    canvas.line(18 * mm, 14 * mm, PAGE_W - 18 * mm, 14 * mm)
    canvas.setFont("CJK", 7.2)
    canvas.drawString(18 * mm, 9.3 * mm, "CS5489 Course Project | 2026-12-01 due")
    canvas.drawRightString(PAGE_W - 18 * mm, 9.3 * mm, f"{doc.page:02d}")
    canvas.restoreState()


doc = BaseDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    leftMargin=18 * mm,
    rightMargin=18 * mm,
    topMargin=22 * mm,
    bottomMargin=19 * mm,
    title="基于 LanCE 概念表示的自然语言图像检索 - 项目方案",
    author="CS5489 Project Group",
    subject="Course project proposal for multimodal image retrieval",
)

frame = Frame(
    doc.leftMargin,
    doc.bottomMargin,
    doc.width,
    doc.height,
    id="main",
)
doc.addPageTemplates(
    [
        PageTemplate(id="cover", frames=[frame], onPage=draw_cover),
        PageTemplate(id="content", frames=[frame], onPage=draw_page),
    ]
)

story = []


# Cover
story += [
    Spacer(1, 16 * mm),
    P("CS5489  COURSE PROJECT", style("CoverEyebrow", size=9, leading=12, color=TEAL)),
    Spacer(1, 10 * mm),
    P("基于 LanCE 概念表示的<br/>自然语言图像检索", COVER_TITLE),
    P("LanCE Concept-Enhanced CLIP Retrieval", COVER_SUB),
    P(
        "一份面向 Google Colab 的项目方案：以 CLIP 双向检索为基础，"
        "以 LanCE 的概念表示、概念擦除和可解释性作为研究改进，"
        "重点比较不同方法在标准检索与组合性任务上的表现。",
        style("CoverBody", size=11.2, leading=19, color=colors.HexColor("#E6EEF5")),
    ),
    Spacer(1, 35 * mm),
    Table(
        [
            [
                P("课程方向", style("CoverLabel", size=8, color=colors.HexColor("#9FB3C8"))),
                P("第五方向：自然语言多模态图像检索", COVER_META),
            ],
            [
                P("核心模型", style("CoverLabel2", size=8, color=colors.HexColor("#9FB3C8"))),
                P("CLIP + LanCE-inspired concept adapter", COVER_META),
            ],
            [
                P("实验平台", style("CoverLabel3", size=8, color=colors.HexColor("#9FB3C8"))),
                P("Google Colab / NVIDIA GPU", COVER_META),
            ],
            [
                P("项目组", style("CoverLabel4", size=8, color=colors.HexColor("#9FB3C8"))),
                P("组号：________    成员：____________________________", COVER_META),
            ],
        ],
        colWidths=[31 * mm, 140 * mm],
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LINEBELOW", (0, 0), (-1, -2), 0.35, colors.HexColor("#355C7D")),
            ]
        ),
    ),
    NextPageTemplate("content"),
    PageBreak(),
]


# Executive summary
story += [
    P("方案摘要", style("Eyebrow", size=8, leading=10, color=TEAL, after=5)),
    P(
        "LanCE 适用于第五方向，但需要重新定义其角色。",
        style("ExecTitle", size=19, leading=26, color=NAVY, after=9),
    ),
    P(
        "LanCE 原本解决的是基于概念的图像分类与域泛化，而不是图文检索。"
        "本项目保留 CLIP 的预训练图文公共表示作为检索主干，将 LanCE 的概念瓶颈、"
        "概念激活和概念擦除作为可解释的视觉表示分支。这样既满足第五方向的检索要求，"
        "也能形成与 LanCE 原论文明确相关的项目贡献。",
        LEAD,
    ),
    Spacer(1, 5),
    card_row(
        [
            ("课程匹配", "高", TEAL),
            ("Colab 可行", "高", DEEP_BLUE),
            ("计算风险", "中", AMBER),
            ("核心风险", "中", CORAL),
        ]
    ),
    Spacer(1, 11),
    callout(
        "一句话定义",
        "研究 LanCE 概念表示能否改善 CLIP 的自然语言图像检索，"
        "并在标准 Recall@K、Winoground 组合性和可解释特征分析三个层面给出证据。",
    ),
    h2("项目主线"),
    bullet("<b>基础系统：</b>冻结 CLIP，完成文本检索图像和图像检索文本。"),
    bullet("<b>轻量适配：</b>只训练双端投影头、Adapter 或 LoRA，不从头训练基础模型。"),
    bullet("<b>LanCE 改造：</b>将概念激活映射为可训练残差，融入 CLIP 图像特征。"),
    bullet("<b>概念擦除：</b>探索 DDO 或正交约束是否能抑制无关语义。"),
    bullet("<b>评价：</b>Recall@K、mAP、中位排名、Winoground 三项得分。"),
    bullet("<b>课程分析：</b>PCA、t-SNE、KMeans、数据分布、消融和失败案例。"),
    h2("预期贡献"),
    P(
        "本项目不以重新训练 CLIP 为目标，而是研究“概念瓶颈是否值得迁移到跨模态检索”。"
        "即使概念分支没有提高总体 Recall，只要能够说明它在哪些语义子集、"
        "哪些组合性样本和哪些计算条件下有效或失效，仍然构成有价值的研究结果。",
        BODY,
    ),
    PageBreak(),
]


# 1
story += section(1, "项目定义", "研究范围、技术边界与成功标准")
story += [
    h2("1.1 项目背景"),
    P(
        "自然语言图像检索要求系统在同一个表示空间中匹配图像与文本。CLIP 通过"
        "大规模图文对比预学习到这种公共空间，因此无需从头训练基础模型即可建立"
        "双向检索系统。然而，CLIP 的全局语义匹配并不保证正确处理属性绑定、"
        "空间关系、动作参与者和词序变化。",
        BODY,
    ),
    P(
        "LanCE 提供了另一种可解释思路：将视觉特征映射到概念空间，并通过域描述符"
        "正交性降低领域特定概念的影响。它的概念表示与 CLIP 的视觉编码器可以直接"
        "结合，但其原有分类目标和数据集并不包含检索任务。",
        BODY,
    ),
    h2("1.2 项目边界"),
    make_table(
        [
            ["范围内", "范围外"],
            [
                "Flickr30K、COCO 检索子集、Winoground",
                "从零训练视觉语言基础模型",
            ],
            [
                "冻结 CLIP，训练轻量投影、Adapter 或 LoRA",
                "完整微调 CLIP 的数十亿级参数",
            ],
            [
                "双向检索、Recall@K、mAP、组合性分析",
                "部署大规模商业搜索系统",
            ],
            [
                "LanCE 概念表示与概念擦除的适配",
                "直接沿用 LanCE 的图像分类输出",
            ],
            [
                "Colab 可运行的实验与可复现代码",
                "包含大型数据集或模型的课程压缩包",
            ],
        ],
        [86 * mm, 86 * mm],
        small=True,
    ),
    Spacer(1, 8),
    h2("1.3 成功标准"),
    bullet("完成可运行的 CLIP 双向检索系统，并在 held-out test 上报告标准指标。"),
    bullet("完成至少三种方法比较：原始 CLIP、InfoNCE 适配、LanCE 概念增强。"),
    bullet("完成概念擦除或正交约束的探索性消融。"),
    bullet("完成 Winoground 组合性分析和至少一个典型失败案例展示。"),
    bullet("完成 PCA、t-SNE、KMeans 以及图文数据的可视化分析。"),
    bullet("代码、配置、README 和实验结果可以在 Colab 中按步骤复现。"),
    PageBreak(),
]


# 2
story += section(2, "研究问题与假设", "让项目从“跑模型”提升为“有比较的研究”")
story += [
    callout(
        "主研究问题",
        "LanCE 的概念表示能否改善 CLIP 的自然语言图像检索，尤其是属性、关系和组合性理解？",
        DEEP_BLUE,
        SKY,
    ),
    h2("2.1 子问题"),
    bullet("原始 CLIP 的检索能力如何随 caption 长度、对象数量、动作和关系复杂度变化？"),
    bullet("只训练轻量投影头或 Adapter，能否在 Colab 资源下改善域内检索？"),
    bullet("概念激活是否能让模型更关注颜色、场景、物体、动作和关系？"),
    bullet("概念擦除和 DDO 是否会去除无关语义，还是也会损失有用信息？"),
    bullet("这些方法在 Winoground 的对象、属性、关系和词序变化上是否有效？"),
    bullet("概念增强是否带来额外维度、显存、延迟或开放域泛化代价？"),
    h2("2.2 可检验假设"),
    make_table(
        [
            ["假设", "预期观察", "对应实验"],
            [
                "H1：CLIP 在全局语义上稳定，但组合性容易失败",
                "Winoground Group Score 明显低于标准 Retrieval Recall",
                "E1 零样本基线",
            ],
            [
                "H2：轻量 InfoNCE 可改善域内检索，但可能损害开放域表现",
                "Flickr30K 提升，Winoground 不一定提升",
                "E2 与 E1 对比",
            ],
            [
                "H3：概念分支更可能改善属性或关系子集",
                "总体指标变化有限，但特定概念子集提升",
                "E3 分概念分析",
            ],
            [
                "H4：概念擦除存在信息取舍",
                "去除域信息同时可能删除有用属性",
                "E4 消融与失败案例",
            ],
        ],
        [57 * mm, 64 * mm, 51 * mm],
        small=True,
    ),
    Spacer(1, 8),
    callout(
        "结果边界",
        "方案接受负面结果。若 LanCE 概念分支不能提高总体 Recall，"
        "项目将分析其适用语义、退化来源和与原始 CLIP 的互补性，"
        "而不是为了得到正向结果反复调整测试集。",
        AMBER,
        colors.HexColor("#FFF8E6"),
    ),
    PageBreak(),
]


# 3
story += section(3, "技术基础", "CLIP 对比预训练、LanCE 概念瓶颈与二者差距")
story += [
    h2("3.1 CLIP 为何能形成公共表示"),
    P(
        "CLIP 使用独立的图像编码器和文本编码器，将每个样本映射到同一向量空间。"
        "训练 batch 中正确配对的图文互为正样本，其余样本构成负样本。"
        "通过对称交叉熵优化，匹配样本的余弦相似度升高，不匹配样本被推远。",
        BODY,
    ),
    codebox(
        "z_i = normalize(ImageEncoder(image_i))\n"
        "t_j = normalize(TextEncoder(caption_j))\n"
        "S_ij = z_i · t_j / temperature\n\n"
        "L = 1/2 * [CE(S, labels) + CE(S.T, labels)]\n"
        "labels = [0, 1, ..., batch_size - 1]"
    ),
    P(
        "该目标形成的是批内对比学习。图像与文本空间的几何关系决定了零样本检索能力，"
        "但对比预训练并不能显式保证属性绑定和关系组合正确。",
        BODY_SMALL,
    ),
    h2("3.2 LanCE 可复用的模块"),
    make_table(
        [
            ["LanCE 组成", "原用途", "在检索项目中的改造"],
            ["CLIP 编码器", "图像/文本特征", "冻结的图像/文本检索主干"],
            ["概念嵌入", "将视觉特征投影到概念空间", "构造可解释概念激活"],
            ["概念瓶颈", "分类与可解释决策", "投影为视觉残差特征"],
            ["DDO/正交正则", "抑制域特定概念", "研究概念擦除对检索的影响"],
            ["概念分析", "解释分类决策", "解释检索成功、失败与语义偏差"],
        ],
        [34 * mm, 60 * mm, 78 * mm],
        small=True,
    ),
    Spacer(1, 8),
    h2("3.3 需要补齐的差距"),
    callout(
        "LanCE 不是现成检索系统",
        "仓库没有 query/gallery 索引、图文相似度排序、Recall@K、mAP、"
        "双向检索或 Winoground 评测。项目需要自行实现这些模块，"
        "并将 LanCE 的分类目标替换为对称 InfoNCE 检索目标。",
        CORAL,
        colors.HexColor("#FDECEC"),
    ),
    PageBreak(),
]


# 4
story += section(4, "系统设计", "从 CLIP 基线到 LanCE 概念增强检索")
story += [
    h2("4.1 总体架构"),
    Table(
        [
            [
                P("图像", TABLE_HEADER),
                P("CLIP Image Encoder", TABLE_HEADER),
                P("图像公共特征 v_i", TABLE_HEADER),
            ],
            [
                P("Caption", TABLE_HEADER),
                P("CLIP Text Encoder", TABLE_HEADER),
                P("文本公共特征 t_j", TABLE_HEADER),
            ],
        ],
        colWidths=[27 * mm, 77 * mm, 68 * mm],
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DEEP_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.6, DEEP_BLUE),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#6B8FAB")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        ),
    ),
    Spacer(1, 4),
    Table(
        [
            [
                P("↓", style("Arrow", font="Helvetica-Bold", size=18, color=TEAL, align=TA_CENTER)),
                P(
                    "↓",
                    style("Arrow2", font="Helvetica-Bold", size=18, color=TEAL, align=TA_CENTER),
                ),
            ],
            [
                P("概念激活 c_i = v_i E.T", TABLE_TIGHT := TABLE),
                P("文本投影 B(t_j)", TABLE_TIGHT),
            ],
        ],
        colWidths=[86 * mm, 86 * mm],
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), PALE_TEAL),
                ("BOX", (0, 1), (-1, 1), 0.5, TEAL),
                ("INNERGRID", (0, 1), (-1, 1), 0.5, TEAL),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        ),
    ),
    Table(
        [
            [
                P(
                    "↓",
                    style("Arrow3", font="Helvetica-Bold", size=18, color=TEAL, align=TA_CENTER),
                ),
                P(
                    "↓",
                    style("Arrow4", font="Helvetica-Bold", size=18, color=TEAL, align=TA_CENTER),
                ),
            ],
            [
                P("v'_i = normalize(v_i + lambda * A(c_i))", TABLE),
                P("t'_j = normalize(B(t_j))", TABLE),
            ],
        ],
        colWidths=[86 * mm, 86 * mm],
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), SKY),
                ("BOX", (0, 1), (-1, 1), 0.5, DEEP_BLUE),
                ("INNERGRID", (0, 1), (-1, 1), 0.5, DEEP_BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        ),
    ),
    Spacer(1, 4),
    P(
        "双向余弦匹配  →  InfoNCE 训练  →  Top-K 检索与评价",
        style("FlowEnd", size=10, leading=15, color=NAVY, align=TA_CENTER, before=5, after=10),
    ),
    h2("4.2 方法版本"),
    make_table(
        [
            ["编号", "方法", "训练内容", "研究目的"],
            ["E1", "CLIP zero-shot", "无", "建立可复现基线"],
            ["E2", "CLIP + InfoNCE adapter", "双端投影/Adapter", "验证轻量跨模态微调"],
            ["E3", "CLIP + LanCE concept residual", "概念分支 + 文本投影", "验证概念增强检索"],
            ["E4", "Concept-erased / DDO variant", "概念分支 + 正则", "验证概念擦除与正交约束"],
            ["E5", "Feature ablation", "固定训练配置", "比较特征与融合权重"],
        ],
        [16 * mm, 56 * mm, 49 * mm, 53 * mm],
        small=True,
        align_center={0},
    ),
    Spacer(1, 7),
    h2("4.3 检索损失"),
    codebox(
        "S = v_prime @ t_prime.T / tau\n"
        "labels = torch.arange(S.size(0), device=S.device)\n"
        "loss = (cross_entropy(S, labels) + cross_entropy(S.T, labels)) / 2"
    ),
    P(
        "CLIP 编码器保持冻结。可训练部分仅包括概念残差、图像/文本投影、"
        "可学习温度和可选的正则项，以降低显存压力并保留开放域表示。",
        BODY_SMALL,
    ),
    PageBreak(),
]


# 5
story += section(5, "数据与实验协议", "开发集、验证集、测试集和组合性测试必须分开")
story += [
    make_table(
        [
            ["数据用途", "数据集", "使用方式", "关键输出"],
            [
                "主训练与检索",
                "Flickr30K",
                "官方 train / val / test；训练子集用于 3-fold",
                "双向 Recall@K、mAP",
            ],
            [
                "泛化验证",
                "MSCOCO retrieval subset",
                "固定样本子集；不参与调测试参数",
                "跨数据集性能",
            ],
            [
                "组合性测试",
                "Winoground",
                "仅作 held-out 测试；不用于超参数搜索",
                "Text/Image/Group Score",
            ],
            ["课程可视化", "上述数据子集", "样本、caption、聚类与失败案例", "PCA/t-SNE/KMeans 图"],
        ],
        [27 * mm, 37 * mm, 67 * mm, 43 * mm],
        small=True,
    ),
    Spacer(1, 10),
    h2("5.1 交叉验证与最终评估"),
    P(
        "课程评分要求体现训练/验证和交叉验证。本项目只在 Flickr30K 的小规模固定子集上"
        "执行 3-fold 超参数搜索，不重复训练完整数据。每一轮用两个 fold 训练、一个 fold 验证；"
        "根据平均验证指标选择配置。最终模型只在官方 test split 上评估一次。",
        BODY,
    ),
    make_table(
        [
            ["阶段", "数据", "允许用于"],
            ["训练", "Flickr30K train", "学习投影、概念分支和温度"],
            ["验证/交叉验证", "Flickr30K train 内固定 folds", "调学习率、lambda、温度和维度"],
            ["最终测试", "Flickr30K test", "只报告最终结果"],
            ["组合性测试", "Winoground", "只评估，不参与调参"],
        ],
        [35 * mm, 67 * mm, 72 * mm],
        small=True,
    ),
    Spacer(1, 10),
    h2("5.2 必须报告的指标"),
    make_table(
        [
            ["类别", "指标"],
            ["检索", "Text-to-Image 与 Image-to-Text 的 Recall@1/5/10、Median Rank、mAP"],
            ["组合性", "Winoground Text Score、Image Score、Group Score"],
            ["可解释性", "概念子集成功率、概念擦除前后变化、典型成功/失败案例"],
            ["效率", "额外参数量、训练时间、推理延迟、峰值显存、特征存储大小"],
        ],
        [35 * mm, 139 * mm],
        small=True,
    ),
    Spacer(1, 8),
    callout(
        "测试纪律",
        "Winoground 是很小的组合性基准。为了保证结论可信，本方案不把它用于调参，"
        "并同时报告域内检索结果、零样本组合性结果和逐样本变化。",
        DEEP_BLUE,
        SKY,
    ),
    PageBreak(),
]


# 6
story += section(6, "实验设计与分析", "覆盖评分表中的方法、特征、聚类和可视化")
story += [
    h2("6.1 消融实验"),
    make_table(
        [
            ["变量", "建议取值", "检查的问题"],
            ["概念残差权重 lambda", "0.1, 0.3, 0.5", "概念信息是否适量有用"],
            ["温度 tau", "0.05, 0.07, 0.10", "匹配分布是否过尖/过平"],
            ["投影维度", "256, 512", "容量与过拟合的平衡"],
            ["概念词表规模", "小/中", "概念覆盖与噪声"],
            ["文本端投影", "有/无", "是否必须双端适配"],
            ["DDO/正交正则", "开/关", "概念擦除的收益与代价"],
        ],
        [41 * mm, 54 * mm, 79 * mm],
        small=True,
    ),
    Spacer(1, 9),
    h2("6.2 降维与聚类"),
    P(
        "对原始 CLIP 图像特征、文本特征、概念激活、概念增强特征分别执行标准化、"
        "PCA、t-SNE 和 KMeans。PCA 报告累计解释方差；t-SNE 按场景、对象数量、"
        "caption 长度、检索正确性和 Winoground 成功/失败着色。"
        "KMeans 用于发现语义簇和错误检索聚集。",
        BODY,
    ),
    make_table(
        [
            ["分析对象", "可视化", "研究问题"],
            ["图像与文本公共空间", "PCA + t-SNE", "图文配对是否靠近"],
            ["概念激活", "PCA + 热力图", "概念是否对应属性或关系"],
            ["错误检索样本", "KMeans + 案例图", "错误集中在哪些语义簇"],
            ["Winoground", "逐样本差分表", "交换主语、对象、关系后何处失败"],
        ],
        [48 * mm, 47 * mm, 79 * mm],
        small=True,
    ),
    Spacer(1, 9),
    h2("6.3 数据探索"),
    bullet("caption 长度、名词/动词/形容词和关系词分布。"),
    bullet("单对象、多对象、人物、动作和复杂场景比例。"),
    bullet("图像分辨率、长宽比、重复 caption 和近似图像检查。"),
    bullet("每个检索难度的样本数量，避免只在简单子集上报告。"),
    bullet("随机样本和典型失败样本的图文网格。"),
    PageBreak(),
]


# 7 - implementation steps
story += section(7, "可执行步骤", "按依赖顺序推进，每一步都有产物与验收条件")
story += [
    P(
        "以下步骤按 2026-11-13 至 2026-12-01 的剩余时间设计。"
        "先保证完整闭环，再增加概念分支和复杂分析。每一步完成后保存配置、"
        "日志和结果，以便回退。",
        BODY,
    )
]

step_rows = [
    ["步骤", "工作内容", "产物", "验收条件"],
    [
        "0 范围冻结",
        "确认方向、组号、成员、最终指标和任务边界",
        "一页范围说明",
        "全组对 E1-E4 实验矩阵达成一致",
    ],
    [
        "1 Colab 环境",
        "启用 GPU，安装 torch、CLIP、faiss/NumPy、sklearn",
        "requirements.txt、环境日志",
        "GPU 可见；随机图文编码成功",
    ],
    [
        "2 数据管线",
        "下载 Flickr30K/COCO 子集，检查路径和标注",
        "data manifest、样例表",
        "图文一一对应，抽查无错配",
    ],
    [
        "3 特征缓存",
        "冻结 CLIP 提取图像/文本特征并 L2 归一化",
        "features/*.pt",
        "缓存可重载，维度与数量正确",
    ],
    [
        "4 E1 基线",
        "实现图文相似度、Top-K 和双向指标",
        "baseline_results.json",
        "报告 R@1/5/10、mAP、Median Rank",
    ],
    [
        "5 E2 适配",
        "训练双端投影/Adapter，使用对称 InfoNCE",
        "adapter checkpoint",
        "验证集优于或至少接近基线",
    ],
    [
        "6 概念词表",
        "构造对象、颜色、动作、场景、关系概念 prompt",
        "concepts.json",
        "概念无重复、覆盖主要语义",
    ],
    [
        "7 E3 概念增强",
        "计算 c_i，训练残差 A(c_i) 和文本投影",
        "concept checkpoint",
        "可完成端到端检索与可视化",
    ],
    [
        "8 E4 概念擦除",
        "加入 DDO/正交正则或概念方向消融",
        "ablation_results",
        "与 E3 单变量对比",
    ],
    [
        "9 交叉验证",
        "3-fold 调 lambda、tau、维度和正则权重",
        "cv_results.csv",
        "最终配置由验证集决定",
    ],
    [
        "10 组合性评估",
        "运行 Winoground，输出三项得分和逐样本差异",
        "winoground_results",
        "同时报告域内检索和组合性",
    ],
    [
        "11 课程分析",
        "PCA、t-SNE、KMeans、数据探索、失败案例",
        "figures/、analysis.md",
        "图表能够在报告中独立解释",
    ],
    [
        "12 交付整理",
        "PDF、代码 ZIP、5 分钟视频、贡献声明",
        "最终四类交付物",
        "按提交清单逐项复核",
    ],
]

story += [
    make_table(step_rows, [25 * mm, 62 * mm, 41 * mm, 46 * mm], small=True, align_center={0}),
    Spacer(1, 8),
    callout(
        "关键里程碑",
        "第 4 步完成时，项目已经具备最低可交付闭环；第 9 步完成时，"
        "核心实验已经锁定；第 11 步完成时，报告图表基本齐备。"
        "任何延期优先保证前 11 步，不优先扩展更多模型。",
        TEAL,
        PALE_TEAL,
    ),
    PageBreak(),
]


# 8 Colab
story += section(8, "Colab 执行规范", "避免运行时重置、显存不足和实验不可复现")
story += [
    h2("8.1 推荐硬件策略"),
    make_table(
        [
            ["环境", "建议实验", "限制"],
            ["T4 16 GB", "ViT-B/32；冻结编码器；batch 较小；混合精度", "不做全参数微调"],
            ["L4/A100", "ViT-L/14；较大 batch；更完整消融", "仍需控制训练时间"],
            ["CPU", "数据检查、结果汇总、画图", "不进行 CLIP 训练"],
        ],
        [40 * mm, 82 * mm, 52 * mm],
        small=True,
    ),
    Spacer(1, 8),
    h2("8.2 路径与持久化"),
    codebox(
        "/content/CS5489_Project/          # code + temporary working files\n"
        "/content/drive/MyDrive/CS5489_Project/\n"
        "  data/                            # dataset manifests / small metadata\n"
        "  features/                        # cached CLIP features\n"
        "  checkpoints/                     # trained light-weight heads\n"
        "  outputs/                         # metrics, figures, logs\n"
        "  code_backup/                     # periodic source backup"
    ),
    P(
        "代码和训练过程放在 `/content`，持久化对象写入 Drive。每完成一个阶段即写入结果，"
        "防止 Colab 断开而重复编码。大型公开数据集和模型权重不进入最终课程 ZIP。",
        BODY_SMALL,
    ),
    h2("8.3 Notebook 顺序"),
    make_table(
        [
            ["Notebook", "任务"],
            ["00_colab_setup.ipynb", "GPU、依赖、路径和随机种子检查"],
            ["01_data_exploration.ipynb", "数据下载、清洗、样本统计和图文网格"],
            ["02_extract_clip_features.ipynb", "缓存图像和 caption 特征"],
            ["03_retrieval_baseline.ipynb", "E1 双向检索与指标"],
            ["04_train_adapter.ipynb", "E2 投影/Adapter 的 InfoNCE 训练"],
            ["05_train_lance_branch.ipynb", "E3 概念激活与概念残差"],
            ["06_cross_validation.ipynb", "3-fold 调参和 E4 消融"],
            ["07_winoground_eval.ipynb", "组合性指标和逐样本比较"],
            ["08_visualization_analysis.ipynb", "PCA、t-SNE、KMeans 和案例图"],
        ],
        [72 * mm, 102 * mm],
        small=True,
    ),
    h2("8.4 每个实验必须保存"),
    bullet("配置文件 YAML/JSON、代码 commit 或文件哈希。"),
    bullet("随机种子、GPU 型号、依赖版本、batch size 和训练时长。"),
    bullet("train/val/test 的指标 JSON 与 checkpoint。"),
    bullet("图表的生成脚本或 Notebook 单元，以及失败运行的简短日志。"),
    PageBreak(),
]


# 9 Code deliverables
story += section(9, "代码与交付物", "课程 ZIP 必须让别人能够重新运行")
story += [
    h2("9.1 推荐目录"),
    codebox(
        "ProjectGroup_[组号]_Code/\n"
        "  README.md\n"
        "  requirements.txt\n"
        "  configs/\n"
        "  notebooks/\n"
        "  src/data/\n"
        "  src/encoders/\n"
        "  src/retrieval/\n"
        "  src/losses/\n"
        "  src/lance_concepts/\n"
        "  src/evaluation/\n"
        "  src/visualization/\n"
        "  scripts/\n"
        "  results/                 # small metrics and figures only"
    ),
    h2("9.2 README 必须包含"),
    bullet("数据集准确 URL、版本和目录结构。"),
    bullet("数据预处理命令，以及图像、标注、Winoground 的放置位置。"),
    bullet("CLIP、LanCE 和预训练权重的下载地址。"),
    bullet("特征提取、训练、检索、评估和可视化的完整命令。"),
    bullet("Colab 环境、依赖版本、GPU 假设和随机种子。"),
    bullet("报告中每个主要表格/图对应的配置和脚本。"),
    bullet("不用包含大型数据集或大模型权重。"),
    h2("9.3 报告结构"),
    make_table(
        [
            ["章节", "内容"],
            ["问题与背景", "跨模态检索、CLIP、LanCE 的定位"],
            ["方法", "公共表示、InfoNCE、概念瓶颈和概念擦除改造"],
            ["实验", "数据、交叉验证、方法矩阵和指标"],
            ["结果", "主表、消融、Winoground、效率"],
            ["分析", "PCA、t-SNE、KMeans、失败案例"],
            ["讨论", "收益、代价、适用边界和局限"],
        ],
        [34 * mm, 140 * mm],
        small=True,
    ),
    PageBreak(),
]


# 10 schedule
story += section(10, "时间计划", "从 11 月 13 日到 12 月 1 日的执行节奏")
story += [
    make_table(
        [
            ["日期", "阶段", "必须完成的产物"],
            ["11/13-11/14", "方案确认与分工", "范围、组号、成员、实验矩阵"],
            ["11/15-11/16", "Colab + 数据", "环境、数据 manifest、探索图"],
            ["11/17-11/18", "E1 基线", "双向检索和完整指标"],
            ["11/19-11/21", "E2 Adapter", "InfoNCE 训练、初步结果"],
            ["11/22-11/24", "E3 概念分支", "概念词表、激活、融合模型"],
            ["11/24-11/26", "E4 消融与交叉验证", "DDO 对比、3-fold 选择"],
            ["11/26-11/27", "Winoground", "三项得分、典型失败案例"],
            ["11/27-11/28", "PCA/t-SNE/KMeans", "课程分析图表"],
            ["11/28-11/29", "最终评估与报告", "held-out test、报告初稿"],
            ["11/30", "视频与代码", "5 分钟视频、代码 ZIP、README"],
            ["12/01", "最终复核和提交", "PDF、ZIP、视频、贡献声明"],
        ],
        [27 * mm, 51 * mm, 96 * mm],
        small=True,
    ),
    Spacer(1, 10),
    callout(
        "保底策略",
        "到 11 月 25 日若概念分支仍未稳定，立即锁定 E1+E2，"
        "把 LanCE 作为概念激活可解释分析和失败案例模块；先确保完整提交，"
        "再决定是否继续 E3/E4。",
        CORAL,
        colors.HexColor("#FDECEC"),
    ),
    PageBreak(),
]


# 11 risks/rubric
story += section(11, "风险、分工与评分覆盖", "把不确定性显式写进计划")
story += [
    h2("11.1 主要风险"),
    make_table(
        [
            ["风险", "影响", "应对"],
            ["LanCE 无检索入口", "不能直接运行", "自行实现检索与指标，复用概念思想"],
            ["概念词表不匹配", "概念激活缺少意义", "通用概念集 + 数据子集校验"],
            ["概念增强无提升", "缺少正向结果", "分概念、分难度和失败案例分析"],
            ["Colab 断开", "时间浪费", "checkpoint/features 写入 Drive"],
            ["T4 资源不足", "无法用大模型", "ViT-B/32 主实验；ViT-L/14 仅推理"],
            ["仓库授权不明", "代码再分发风险", "联系作者或独立复现并引用"],
            ["测试集过拟合", "结果不可信", "Winoground 不参与调参"],
        ],
        [49 * mm, 44 * mm, 81 * mm],
        small=True,
    ),
    Spacer(1, 9),
    h2("11.2 分工建议"),
    make_table(
        [
            ["角色", "负责内容", "应交付"],
            ["数据与基线", "数据、缓存、E1/E2、日志", "可复现检索基线"],
            ["概念模型", "概念词表、E3/E4、消融", "概念分支与实验表"],
            ["分析评估", "指标、Winoground、PCA/t-SNE", "评估脚本与图表"],
            ["报告展示", "论文、整合、PDF、视频", "最终材料与一致性检查"],
        ],
        [34 * mm, 75 * mm, 65 * mm],
        small=True,
    ),
    Spacer(1, 9),
    h2("11.3 课程评分覆盖"),
    make_table(
        [
            ["评分项", "本项目证据"],
            ["多方法与特征", "E1-E4 和概念/原始/适配特征"],
            ["训练验证与交叉验证", "Flickr30K 固定子集 3-fold + 独立 test"],
            ["降维/聚类", "PCA、t-SNE、KMeans 与语义簇分析"],
            ["数据探索", "分布、图文样例、难度与重复检查"],
            ["新方法", "LanCE 概念分支和概念擦除"],
            ["结果讨论", "正负结果、语义子集、组合性失败与效率"],
            ["报告/演示/代码", "结构化 PDF、5 分钟演示和可复现代码"],
        ],
        [41 * mm, 133 * mm],
        small=True,
    ),
    PageBreak(),
]


# 12 conclusion/references
story += section(12, "结论与参考资料", "最终执行定位")
story += [
    h2("12.1 最终定位"),
    P(
        "本项目的核心不是“使用 LanCE 做分类”，而是“研究 LanCE 的概念表示能否"
        "迁移到 CLIP 图像检索”。系统以 CLIP 双向检索作为可验证主干，"
        "以 LanCE 概念分支作为主要创新和解释接口，并用原始 CLIP、InfoNCE 适配、"
        "概念增强和概念擦除四类方法进行对照。",
        LEAD,
    ),
    P(
        "该方案能够在 Colab 上分阶段完成，与课程强调的“分析、比较和实验设计”"
        "相一致，并允许概念分支出现负面结果。最终报告应明确区分："
        "检索性能变化、组合性变化、可解释性变化和计算代价。",
        BODY,
    ),
    Spacer(1, 12),
    h2("参考资料"),
    P(
        "[1] Radford et al. Learning Transferable Visual Models From Natural Language Supervision. "
        "https://arxiv.org/pdf/2103.00020",
        BODY_SMALL,
    ),
    P(
        "[2] Thrush et al. Winoground: Probing Vision and Language Models for "
        "Visio-Linguistic Compositionality. https://arxiv.org/pdf/2204.03162",
        BODY_SMALL,
    ),
    P(
        "[3] Zeng et al. Explaining Domain Shifts in Language: Concept Erasing for "
        "Interpretable Image Classification. https://arxiv.org/abs/2503.18483",
        BODY_SMALL,
    ),
    P(
        "[4] LanCE official repository. https://github.com/joeyz0z/LanCE",
        BODY_SMALL,
    ),
    Spacer(1, 15),
    Table(
        [
            [
                P(
                    "提交前最终检查",
                    style("FinalTitle", size=11, leading=15, color=WHITE),
                ),
                P(
                    "PDF 是单文件；代码不含大型数据；视频不超过 5 分钟；"
                    "贡献百分比合计 100%；README 包含数据 URL、预处理命令和目录结构。",
                    style("FinalBody", size=8.5, leading=13, color=WHITE),
                ),
            ]
        ],
        colWidths=[38 * mm, 136 * mm],
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
            ]
        ),
    ),
]


def add_page_number_before_cover_title_draw():
    # Kept as a no-op hook so the final story can be extended without changing
    # the page template ordering.
    pass


def build():
    add_page_number_before_cover_title_draw()
    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    build()
