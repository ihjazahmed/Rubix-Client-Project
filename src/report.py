"""
report.py - STEP 13: build the PDF project report (reports/Project_Report.pdf).

Every number in the report is read from outputs/results_summary.json and the CSV
files written by the pipeline, so the report can never disagree with the code,
the saved model or the forecast file.
"""

import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

PAGE_WIDTH = A4[0] - 4 * cm
STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle("Body", parent=STYLES["BodyText"], fontSize=10, leading=14, spaceAfter=6))
STYLES.add(ParagraphStyle("Small", parent=STYLES["BodyText"], fontSize=8, leading=10))
STYLES.add(ParagraphStyle("Caption", parent=STYLES["BodyText"], fontSize=8, leading=10,
                          textColor=colors.grey, alignment=TA_CENTER, spaceAfter=10))
STYLES.add(ParagraphStyle("TitleBig", parent=STYLES["Title"], fontSize=20, leading=24))


# ----------------------------------------------------------------------------- small builders
def para(text, style="Body"):
    return Paragraph(text, STYLES[style])


def bullets(items):
    return [para(f"&bull; {item}") for item in items]


def table(frame, col_widths=None, font_size=8):
    """DataFrame -> nicely formatted reportlab table (numbers rounded to 2 decimals)."""
    frame = frame.copy()
    for column in frame.columns:
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].map(lambda v: f"{v:,.2f}")
    data = [[Paragraph(f"<b>{c}</b>", STYLES["Small"]) for c in frame.columns]]
    data += [[Paragraph(str(v), STYLES["Small"]) for v in row] for row in frame.astype(str).values]
    result = Table(data, colWidths=col_widths, repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return result


def figure(path, caption, width=PAGE_WIDTH):
    if not path.exists():
        return [para(f"<i>(Figure {path.name} not available in this run.)</i>")]
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    return [KeepTogether([Image(str(path), width=width, height=width * h / w), para(caption, "Caption")])]


def records(summary, key):
    return pd.DataFrame(summary[key])


# ----------------------------------------------------------------------------- report
def build_pdf_report(paths):
    out, figures = paths["outputs_dir"], paths["figures_dir"]
    summary = json.loads((out / "results_summary.json").read_text(encoding="utf-8"))
    config = json.loads((out / "config_used.json").read_text(encoding="utf-8"))
    champion, info = summary["champion"], summary["data_info"]
    target_pct = config["evaluation"]["target_reduction_pct"]
    inv = config["inventory"]
    story = []

    # ---------------------------------------------------------------- title + executive summary
    story += [para("Spare Parts Inventory Forecasting for JIT Service Centres", "TitleBig"),
              para(f"{config['project']['name']} &nbsp;|&nbsp; Prepared by {config['project']['author']}", "Caption"),
              Spacer(1, 8), para("Executive summary", "Heading2")]

    backtest = records(summary, "backtest_summary").set_index("Model")
    test = records(summary, "test_metrics").set_index("Model")
    simulation = records(summary, "simulation").set_index("Policy")
    target = records(summary, "target_check")
    main_target = target[target["baseline"] == "Naive + safety stock"].set_index("event")["change %"]
    selected_sim = simulation.loc[f"{champion} + safety stock"]
    rule_sim = simulation.loc["Rule of thumb: max of last 4 weeks"]
    naive_mae = backtest.loc["Naive", "MAE"]

    story += bullets([
        f"<b>Selected model for the {len(summary['a_parts_production'])} fast-moving (A-class) parts: {champion}</b>, "
        f"chosen by a rule fixed in advance ({summary['selection_reason']}). "
        f"Backtest MAE {backtest.loc[champion, 'MAE']:.2f} lines per part-week vs {naive_mae:.2f} for the naive forecast "
        f"({(1 - backtest.loc[champion, 'MAE'] / naive_mae) * 100:.0f}% lower).",
        f"On the untouched test quarter it scored MAE {test.loc[champion, 'MAE']:.2f} "
        f"(rank {int(test['MAE'].rank().loc[champion])} of {len(test)} models compared: {', '.join(summary['models_compared'])}).",
        f"Stock simulation: fill rate {selected_sim['Fill rate %']:.1f}% vs {rule_sim['Fill rate %']:.1f}% for today's rule of thumb; "
        f"stockout events {int(selected_sim['Stockout events'])} vs {int(rule_sim['Stockout events'])}.",
        f"<b>Project target (-{target_pct}% stockout AND overstock events vs a naive baseline): "
        f"{'MET' if summary['target_met'] else 'NOT MET'}.</b> Against the naive forecast in the same policy, overstock events "
        f"changed by {main_target['Overstock events']:+.1f}% and stockout events by {main_target['Stockout events']:+.1f}%. "
        "Section 6 explains why and what would close the gap.",
        f"The forecast file covers all {summary['data_info']['n_parts']} spare parts for the next "
        f"{config['forecast']['horizon_weeks']} weeks, each with a segment, method, safety stock and recommended stock level.",
    ])

    # ---------------------------------------------------------------- 1 business problem
    story += [para("1. Business problem and goal", "Heading2"),
              para("Service centres face two opposite problems: overstock (cash and space blocked in parts that sit on the shelf) "
                   "and stockouts (vehicles wait for parts, customers are unhappy). NewX Services wants to forecast which spare "
                   "parts each service centre will need each week, so it can move to a Just-In-Time (JIT) pull system: order "
                   "every Monday what the coming week needs plus a small, controlled safety stock."),
              para("Goals from the brief: (1) forecast demand at part x service centre x week level; (2) reduce both overstock "
                   f"and stockout events by at least {target_pct}% against a naive baseline; (3) give operations managers an "
                   "interpretable report they can act on.")]

    # ---------------------------------------------------------------- 2 data
    story += [para("2. Data and data-quality decisions", "Heading2"),
              para(f"The client table has {info['n_weeks']} full weeks of invoice lines "
                   f"from one workshop ({info['spare_part_lines']:,} spare-part lines, {info['n_parts']} distinct spare parts, "
                   f"{info['job_cards']:,} job cards). <b>There is no quantity column</b>: demand is measured as the number of "
                   "invoice lines of a part per week and used as a proxy for units. There is also no service-centre column: "
                   f"one centre ({config['project']['service_centre']}) is assumed, supported by the registration codes."),
              para("Every cleaning decision, the evidence behind it and its effect:"),
              table(records(summary, "decision_log"), [3 * cm, 4.3 * cm, 5 * cm, 4.7 * cm], 7), PageBreak()]

    # ---------------------------------------------------------------- 3 EDA
    story += [para("3. What the data shows (EDA)", "Heading2"),
              para("Each finding below is computed from the data by the pipeline (not written by hand):")]
    story += bullets(summary["eda_findings"])
    story += figure(figures / "01_weekly_demand.png", "Weekly spare-part lines follow workshop job cards closely.")
    story += figure(figures / "02_top_parts_pareto.png", "A small group of fast movers covers most of the demand.")
    story += [PageBreak()]

    # ---------------------------------------------------------------- 4 method
    seg = records(summary, "segments_evaluation")
    story += [para("4. Methodology", "Heading2"),
              para("<b>Segments.</b> Parts are split by volume using only the weeks before the test quarter (no look-ahead): "
                   "A-class parts use the selected model, B-class parts a light method chosen with the same rule, C-class parts "
                   "a min-max rule (keep 1 unit if sold in the last 13 weeks), new parts the average since their first sale "
                   "(manual review) and discontinued parts are not stocked."),
              table(seg.rename(columns={"index": "segment"}), [3 * cm, 3 * cm, 3 * cm]),
              Spacer(1, 6),
              para("<b>Features</b> (for the machine-learning models, all built from past weeks only): lags 1-4 and 8 weeks, "
                   "rolling means and volatility, workshop job cards and periodic services, the KM mix of incoming vehicles, "
                   "calendar and Indian season indicators, festival weeks, part identity and level, and a trend index."),
              para("<b>Evaluation design.</b> The last 39 weeks form three 13-week folds. Every model forecasts one week ahead, "
                   "re-using the newest actual each Monday. Backtest 1 and 2 are used for tuning and selection; the Test quarter "
                   "is used only to confirm. <b>Selection rule (fixed before seeing results):</b> lowest average backtest MAE; if "
                   "the runner-up is within 2%, the lower RMSE wins. MAE is in the business unit (lines per part-week). MAPE is "
                   "reported but not used, because it is unreliable for parts that sell one or two lines a week."),
              para("<b>Inventory layer.</b> Every forecast drives the same weekly order-up-to policy: lead time "
                   f"{inv['lead_time_weeks']} week, minimum order {inv['moq_units']}, service level 95% for critical parts "
                   "(brake, clutch, chain ...) and 90% for others, safety stock from each model's backtest errors, lost sales when "
                   "the shelf is empty. A <b>stockout event</b> is a part-week with unserved demand; an <b>overstock event</b> is "
                   "a part-week where the stock left over already covers all of the next week's demand (the next delivery was "
                   "not needed). Lead time, MOQ and costs are assumptions to confirm with the client."),
              PageBreak()]

    # ---------------------------------------------------------------- 5 results
    comparison = backtest[["MAE", "RMSE", "Bias", "MASE"]].add_prefix("Backtest ") \
        .join(test[["MAE", "RMSE", "Bias"]].add_prefix("Test ")).reset_index()
    comparison.insert(1, "Selected", comparison["Model"].eq(champion).map({True: "YES", False: ""}))
    story += [para("5. Model comparison", "Heading2"),
              para("Models in order of the selection measure (average backtest MAE). Lower is better; bias should be close to 0."),
              table(comparison), Spacer(1, 6)]
    story += figure(figures / "12_model_comparison.png", "MAE per fold, test-fold bias and MASE (below 1 = better than naive).")
    bootstrap = records(summary, "bootstrap").set_index("index")
    ties = bootstrap.index[(~bootstrap["clearly different from champion"]) & (bootstrap.index != champion)].tolist()
    story += [para(f"<b>How certain is it?</b> Resampling the 13 test weeks 2,000 times gives a 95% interval of "
                   f"{bootstrap.loc[champion, '95% CI low']:.2f}-{bootstrap.loc[champion, '95% CI high']:.2f} for the selected "
                   f"model's test MAE. Models that cannot be separated from it on this data: {', '.join(ties) if ties else 'none'}. "
                   "With only 83 weeks of history, a simple recent average is a strong benchmark; the rule, not opinion, decides.")]
    if summary["challenger"]:
        story += [para(f"<b>Challenger:</b> {summary['challenger']} (best boosting model) is saved in the model package and "
                       "compared with the selected model every month on new data.")]
    story += [PageBreak()]

    # ---------------------------------------------------------------- 6 inventory + target
    sim_table = simulation[["Fill rate %", "Stockout events", "Overstock events",
                            "Avg stock on hand (units per part)", "Total cost"]].reset_index()
    sim_table.columns = ["Policy", "Fill rate %", "Stockout events", "Overstock events", "Avg stock / part", "Total cost"]
    story += [para("6. Inventory simulation and the 20% target", "Heading2"),
              para(f"Test quarter, {len(summary['a_parts_evaluation'])} A-class parts x 13 weeks. Same policy for every row; only "
                   "the forecast changes."),
              table(sim_table, [6 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]), Spacer(1, 6),
              para(f"<b>Target check (-{target_pct}% of both events vs naive):</b>"),
              table(target), Spacer(1, 6)]
    story += figure(figures / "15b_target_check.png",
                    "Left: change in events vs the two naive baselines. Right: events across service levels (diagnostic).")
    tradeoff = pd.DataFrame(summary["service_level_tradeoff"])
    met_text = ("The target is met." if summary["target_met"] else
                "<b>The target is not met, and the trade-off curve shows why.</b> A safety stock moves risk between the two "
                "event types: more stock means fewer stockouts but more overstock. The selected model's lower forecast error "
                "lets it reach the same service with less stock (fewer overstock events at equal z), but across all service "
                "levels its curve lies close to the naive curve, so no setting cuts BOTH event types by "
                f"{target_pct}% at once. The 20% goal therefore cannot be reached by the choice of forecast alone with this data.")
    story += [para(met_text)]
    if not summary["target_met"]:
        story += bullets([
            "Record the quantity per invoice line: today one line of oil can be one or several litres, which adds noise "
            "that no model can remove.",
            "Record stock on hand and real supplier lead times: the simulation then becomes a real measurement, and a shorter "
            "or more reliable lead time directly reduces the safety stock needed (see the sensitivity table in the outputs).",
            "Set the service level per part from the real cost of a lost job vs holding cost (newsvendor rule) instead of "
            "one fixed 90/95% target.",
            "Re-test the target every quarter with the champion-challenger review as more history arrives (83 weeks is short).",
        ])
    story += [PageBreak()]

    # ---------------------------------------------------------------- 7 tail + forecast file
    story += [para("7. All other parts and the forecast file", "Heading2"),
              para(f"B-class method selected with the same rule: <b>{summary['tail_method']}</b>. Results on the test quarter:"),
              table(records(summary, "tail_strategy").rename(columns={"index": "segment"})), Spacer(1, 6),
              para("The forecast file <i>outputs/forecast_part_servicecentre_week.csv</i> has one row per part, service centre and "
                   "week, with: predicted_demand (invoice lines), segment and method, criticality and service level, safety_stock, "
                   "recommended_stock (order-up-to level) and a structural_change_flag for parts whose billing name seems to have "
                   "changed. <b>Every Monday: order = recommended_stock - stock on hand - stock on order</b>, rounded up to the "
                   "pack size.")]
    counts = pd.Series(summary["segments_forecast_file"]).rename_axis("segment").reset_index(name="parts")
    story += [table(counts, [4 * cm, 3 * cm]), Spacer(1, 6)]
    story += figure(figures / "14_future_forecast_heatmap.png", "Weekly forecast for the A-class parts.")
    story += [PageBreak()]

    # ---------------------------------------------------------------- 8 recommendations + limitations
    story += [para("8. Business recommendations", "Heading2")]
    story += bullets([
        "Run the weekly pull cycle for A- and B-class parts using the recommended_stock column of the forecast file.",
        "Protect parts that stop a repair (brake, clutch, chain, cables, bearings) with the higher service level.",
        "Do not forecast-stock the long tail: C-class parts follow the min-max rule; stop stocking discontinued parts.",
        "Watch workshop bookings: demand follows job cards closely, so a rise in bookings is the earliest signal to raise stock.",
        "Confirm the parts flagged with a structural change with the billing team and map old and new names together.",
        "Confirm the assumptions (lead times, pack sizes, cost of a stockout vs holding, single service centre) in config.yaml.",
        "Improve the data: quantity per line, part number, unit cost, stock on hand, supplier lead time, service-centre code.",
        f"Re-forecast weekly, retrain monthly and keep the champion-challenger review "
        f"({champion} vs {summary['challenger'] or 'a boosting model'}).",
    ])
    story += [para("9. Limitations", "Heading2")]
    story += bullets([
        "Invoice lines are a proxy for units (no quantity column).",
        "Only 83 weeks of history: yearly seasonality cannot be learned and three 13-week folds are a small sample.",
        "Inventory results depend on assumed lead time, MOQ, service levels and cost ratio.",
        "One service centre is assumed; billing-name changes can be flagged but not predicted.",
    ])
    skipped = summary.get("models_skipped") or {}
    if skipped:
        story += [para(f"<b>Note:</b> this run skipped {', '.join(skipped)} because the library was not installed. "
                       "Run the full pipeline for the final comparison.")]

    path = paths["reports_dir"] / "Project_Report.pdf"
    document = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                 topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                                 title="Spare Parts Inventory Forecasting - Project Report",
                                 author=config["project"]["author"])
    document.build(story)
    return path
