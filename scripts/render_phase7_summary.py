"""Render the two-page supervisor research summary with ReportLab."""
from pathlib import Path


def main():
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    ink = colors.HexColor("#132331")
    teal = colors.HexColor("#006B67")
    subdued = colors.HexColor("#405765")
    tint = colors.HexColor("#EAF5F2")
    rule = colors.HexColor("#B7CBCE")
    width, height = A4
    style = {
        "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=30, leading=33,
                                textColor=ink, spaceAfter=12),
        "deck": ParagraphStyle("Deck", fontName="Helvetica", fontSize=12, leading=17,
                               textColor=subdued, spaceAfter=12),
        "label": ParagraphStyle("Label", fontName="Helvetica-Bold", fontSize=9, leading=12,
                                textColor=teal, spaceAfter=10),
        "heading": ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=15, leading=19,
                                  textColor=ink, spaceBefore=9, spaceAfter=5),
        "body": ParagraphStyle("Body", fontName="Helvetica", alignment=TA_LEFT, fontSize=10.5, leading=15,
                               textColor=ink, spaceAfter=8),
        "small": ParagraphStyle("Small", fontName="Helvetica", fontSize=9, leading=13, textColor=subdued),
    }

    def p(text, kind="body"):
        return Paragraph(text, style[kind])

    def table(rows, widths):
        grid = Table(rows, colWidths=widths, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), teal),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [tint, colors.white]),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (0, 1), (-1, -1), ink),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, -1), (-1, -1), .5, rule),
        ]))
        return grid

    page_one = [
        p("18 DECEMBER 2026  /  IIT KANPUR RISE  /  DEVELOPMENT RESEARCH", "label"),
        p("Knowing an answer is wrong<br/>and knowing what will help", "title"),
        p("Computational Metacognition in Artificial Intelligence<br/>"
          "Namgay D Wangchuk &nbsp;|&nbsp; Supervisor Prof. Lalit Saraswat", "deck"),
        p("The question", "heading"),
        p("When does a reasoning system's judgment about its own reliability help it decide whether to answer, "
          "retrieve evidence, revise or abstain? An external checker may correct an answer independently. "
          "It becomes part of a monitoring-control loop when a signal about the current reasoning influences "
          "what the system does next."),
        p("What the project adds", "heading"),
        p("Nelson and Narens already distinguished monitoring and control. This project specifies three empirical "
          "tests for that distinction in a reasoning system: whether an answer is assessed reliably, whether "
          "the controller responds to a perturbed assessment, and whether paying for that assessment improves "
          "decisions relative to simpler controls."),
        p("A two-state example", "heading"),
        p("Suppose the current answer has a 60% chance of being correct in both states. Retrieval raises correctness "
          "to 90% in one state and leaves it at 60% in the other, at cost .10. An exact 60% score cannot tell "
          "the states apart. A slightly less accurate forecast that distinguishes them supports utility .70, "
          "versus .65 from the exact forecast, under unit reward for correctness."),
        p("How to situate the argument", "heading"),
        p("<b>Flavell and Nelson-Narens</b> distinguish goals, knowledge, monitoring and control. <b>Piccinini</b> "
          "asks which organized components implement the roles. <b>Chalmers</b> asks which causal transitions the "
          "implementation supports. <b>Pylyshyn</b> warns that comparable outputs leave the process open. "
          "<b>Van Gelder</b> asks how the process evolves over time."),
        p("Claim only what the evidence reaches", "heading"),
        p("A reviewer judging its own emitted answer is an own-output test. The scored interface does not show "
          "privileged access to the model's internal reasoning. The present causal evidence concerns "
          "the implemented composite controller."),
    ]
    page_two = [
        p("DEVELOPMENT EVIDENCE  /  DECISIONS FOR THE DISCUSSION", "label"),
        p("What the experiments show", "title"),
        p("Three independent training seeds per objective. The same 144 theories were used for paired "
          "reasoning and fixed-candidate review comparisons.", "deck"),
        table([["Training objective", "Reasoning", "Fixed-candidate review"],
               ["Frozen Qwen", "43.1%", "43.1%"], ["Reasoning-only", "61.3%", "60.0%"],
               ["Review-only", "57.4%", "75.0%"], ["Joint", "66.0%", "53.2%"]], [210, 108, 170]),
        Spacer(1, 10),
        p("The paired specialization interaction was +19.0 percentage points (exploratory 95% interval "
          "5.8 to 32.0). Two joint seeds labeled every fixed candidate Correct at the decision threshold. "
          "The result supports relative specialization and leaves response priors and calibration open."),
        p("A simpler controller matched accuracy", "heading"),
        table([["Development trajectory policy", "Correct / 96", "Optional padded slots"],
               ["Integrated review", "64", "25,984"], ["Score-free refit", "64", "3,360"],
               ["Matched seeded repetition", "56", "25,984"],
               ["Unconditional revision", "73", "21,504"]], [210, 108, 170]),
        Spacer(1, 10),
        p("The value of review depends on its alternative. Separately, the live rehearsal gave 27 vs 32 errors "
          "on 76 eligible cases with 95 optional forwards each. The four-family exact test gave p = .125. "
          "Neither result is confirmatory."),
        p("Questions for the meeting", "heading"),
        p("What would show that the model itself uses information about its reasoning? When does an independent "
          "verifier become part of a metacognitive loop? Which signals tell the controller that a premise "
          "is recoverable or a revision is likely to help?"),
        p("<b>Custody gate.</b> The reserve remains sealed. The frozen v1.1 family rule needs a registered "
          "independent custodian or isolated runner and certified parent-template inputs before enrollment.", "small"),
    ]

    def footer(canvas, doc):
        canvas.setStrokeColor(rule)
        canvas.line(48, 42, width - 48, 42)
        canvas.setFillColor(subdued)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(48, 28, "IIT Kanpur RISE  /  Supervisor research summary")
        canvas.drawRightString(width - 48, 28, str(doc.page))

    output = Path("output/pdf/phase7_research_summary.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=(width, height), leftMargin=48, rightMargin=48,
                            topMargin=43, bottomMargin=55, title="Computational Metacognition: Research Summary",
                            author="Namgay D Wangchuk", invariant=1)
    doc.build([*page_one, PageBreak(), *page_two], onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    main()
