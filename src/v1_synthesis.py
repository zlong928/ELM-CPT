from __future__ import annotations
import json, re, time, urllib.request, sys
from backend import slot
from typing import Any, Dict, List, Optional, Set, Tuple

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
BACKREF_RE = re.compile(
    r"\b(?:in\s+this\s+(?:study|paper|work|article|experiment|report|investigation)|"
    r"the\s+(?:authors?|researchers?|present\s+study|current\s+study|above\s+(?:text|passage)|provided\s+(?:text|passage))|"
    r"according\s+to\s+the\s+(?:text|passage|paper|study|table|figure)|"
    r"as\s+(?:shown|reported|described|mentioned)\s+in\s+(?:the\s+(?:text|study|paper)|table\s*\d|fig(?:ure)?\.?\s*\d))\b",
    re.I,
)

SYSTEM_PROMPT = """You are a senior scientist creating a Continued Pre-Training (CPT) corpus for Engineering Living Materials (ELMs) strictly aligned with the Microsoft LMOps (Instruction Pre-Training) multitask standard.

Given a cleaned scientific paper excerpt, return ONLY one valid minified JSON object (no markdown fences):
{"elm_relevant":true,"reject_reason":"","domain_summary":"1-2 dense sentences on living chassis, matrix, fabrication, and quantitative mechanism.","context_qa":[{"task_type":"method_formulation|quantitative_table|comparative_attribution|multiple_choice_cot|claim_verification|cot_reasoning","q":"...","a":"..."}],"closed_book_qa":[{"task_type":"mechanism_causality|tradeoff_failure|directional_what_if|design_principle","q":"...","a":"..."}]}

RULES:
1. 100% English ONLY, zero Chinese. Concise, high-density scientific prose (35-75 words per answer). Normalize obvious OCR unit/exponent glitches from the source (e.g., write "10^5 Hz", "g m^-3 h^-1", "um" instead of garbled "105 Hz", "g.m3.h1"), and NEVER invent materials or matrices absent from the excerpt.
2. Strict `elm_relevant` filter:
   - true: genuine ELMs, engineered/immobilized living cells or spores, living hydrogels/biofilms/microcapsules/nanocoatings, MICP/biocement, MFC/electroactive biofilms, living biofactories/biocatalysts, bacterial cellulose/mycelium composites, bioremediation biofilm carriers, living biosensors, and ELM reviews.
   - false (return empty QA lists): pure clinical trials without an engineered material matrix; retail food/dairy/beverage sensory, texture, or shelf-life studies (e.g., yogurt, Doogh, cheese, juice, ice cream, meat) where gums, plant extracts, or prebiotics are simply mixed into food rather than forming an engineered encapsulation shell or living material scaffold; or off-topic papers.
3. `context_qa` (exactly 3 pairs with DIVERSE formats & task types):
   - Pair 1 (`method_formulation` OR `quantitative_table` OR `comparative_attribution`): grounded strictly in exact materials, concentrations, fabrication steps, quantitative metrics, and controls.
   - Pair 2 (`multiple_choice_cot`): a challenging 4-option multiple-choice question grounded in the excerpt (`q` must include `Options: A) ... B) ... C) ... D) ...` with plausible scientific distractors; `a` must give brief step-by-step reasoning and end with `Answer: <Letter>`).
   - Pair 3 (`claim_verification` OR `cot_reasoning`): either verify a subtle scientific claim against the excerpt (Supported / Refuted / Not determinable from the excerpt, with exact evidence) OR perform a multi-step quantitative/mechanistic derivation from the excerpt.
4. `closed_book_qa` (exactly 2 pairs with 2 DIFFERENT task types):
   - Choose 2 distinct types from `mechanism_causality`, `tradeoff_failure`, `directional_what_if`, and `design_principle` (actively include `directional_what_if`, `tradeoff_failure`, or `design_principle`; do NOT default every paper to `mechanism_causality`).
   - 100% SELF-CONTAINED. FORBIDDEN in `closed_book_qa` (both q and a): "in this study", "the authors", "the paper", "the passage", "the excerpt", "Table", "Figure", "above". Explicitly name the organism/genus, matrix, and process condition inside `q`.
5. Phrasing diversity: NEVER start more than ONE question in the same paper with "Why does" or "How does". Vary openings across questions (e.g., "Predict...", "Evaluate whether...", "Which formulation parameter...", "Compare...", "Determine...", "Suppose...")."""

FEW_SHOT_MESSAGES: List[Dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "DOMAIN: health\nPAPER:\n"
            "# Alginate-Chitosan Core-Shell Microcapsules for Lactobacillus plantarum Delivery\n"
            "L. plantarum (10^10 CFU/mL) was extruded in 2.0% (w/v) sodium alginate into 0.1 M CaCl2 (30 min), then coated in 0.4% (w/v) chitosan (pH 5.5, 20 min; shell 18 um). In simulated gastric fluid (pH 2.0, 2 h), free cells lost 5.8 log CFU/mL, uncoated alginate lost 2.6 log, and 0.4% chitosan-coated beads lost only 0.9 log while releasing 91% viable cells in simulated intestinal fluid (pH 7.4, 4 h). Increasing chitosan to 0.8% thickened the shell to 42 um, lowering SIF swelling from 4.8 to 2.1 and cutting 4 h release to 58%."
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "elm_relevant": True,
                "reject_reason": "",
                "domain_summary": "Lactobacillus plantarum (10^10 CFU/mL) encapsulated in 2.0% Ca-alginate cores coated with 0.4% chitosan (pH 5.5) forms an 18 um polyelectrolyte shell that cuts gastric viability loss from 5.8 to 0.9 log CFU/mL while preserving 91% intestinal release.",
                "context_qa": [
                    {
                        "task_type": "quantitative_table",
                        "q": "Compare the 2 h simulated gastric fluid (pH 2.0) viability losses across free L. plantarum, uncoated 2.0% Ca-alginate beads, and 0.4% chitosan-coated microcapsules.",
                        "a": "Free L. plantarum lost 5.8 log CFU/mL and uncoated 2.0% Ca-alginate beads lost 2.6 log CFU/mL, whereas adding a 0.4% (w/v) chitosan coat (18 um shell) reduced loss to 0.9 log CFU/mL—a 4.9 log improvement over free cells and 1.7 log over uncoated cores.",
                    },
                    {
                        "task_type": "multiple_choice_cot",
                        "q": "Which outcome occurred when chitosan coating concentration was doubled from 0.4% to 0.8% (w/v)? Options: A) Shell thickness shrank from 42 um to 18 um and release rose to 91%; B) Shell thickness rose to 42 um, SIF swelling fell from 4.8 to 2.1, and 4 h release dropped to 58%; C) Gastric loss worsened from 0.9 to 2.6 log CFU/mL with unchanged swelling; D) SIF swelling increased to 4.8 while intestinal release remained 91%.",
                        "a": "Step 1: Doubling chitosan from 0.4% to 0.8% increased shell thickness from 18 um to 42 um. Step 2: The denser polyelectrolyte membrane restricted osmotic expansion in SIF (pH 7.4), dropping swelling from 4.8 to 2.1 and cutting 4 h viable release from 91% to 58%. Answer: B",
                    },
                    {
                        "task_type": "claim_verification",
                        "q": "Evaluate the claim based on the excerpt: 'The 0.8% chitosan-coated microcapsules achieved lower gastric viability loss in pH 2.0 SGF than the 0.4% formulation.'",
                        "a": "Not determinable from the excerpt. While the excerpt reports that 0.8% chitosan thickened the shell to 42 um and reduced SIF swelling (2.1) and 4 h release (58%), it only provides pH 2.0 SGF viability losses for free cells (5.8 log), uncoated alginate (2.6 log), and 0.4% chitosan (0.9 log).",
                    },
                ],
                "closed_book_qa": [
                    {
                        "task_type": "tradeoff_failure",
                        "q": "In Ca-alginate/chitosan core-shell living microcapsules for oral probiotic delivery, what transport trade-off governs optimal chitosan polyelectrolyte shell thickness?",
                        "a": "A thicker chitosan shell increases ionic -NH3+/-COO- barrier density, slowing H+ diffusion and Ca2+ leaching to protect encapsulated bacteria in gastric acid. However, excessive shell thickness restricts osmotic water uptake and network swelling at neutral intestinal pH, trapping viable cells and causing incomplete or delayed release.",
                    },
                    {
                        "task_type": "directional_what_if",
                        "q": "Suppose the chitosan coating pH for Ca-alginate probiotic beads is raised from 5.5 to 7.5 during layer assembly; predict the directional effect on shell integrity and gastric acid protection.",
                        "a": "Because chitosan has a pKa near 6.5, raising coating pH to 7.5 deprotonates its amine groups, weakening electrostatic complexation with anionic alginate carboxylates and inducing chitosan precipitation. The resulting poorly bound, heterogeneous shell provides weaker barrier resistance to H+ influx and higher gastric viability loss.",
                    },
                ],
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": (
            "DOMAIN: environment\nPAPER:\n"
            "# Polypropylene Fiber-Reinforced MICP Sand Biocementation by Sporosarcina pasteurii\n"
            "Silica sand with 0-0.8% (w/w) 12 mm polypropylene (PP) fibers was treated with Sporosarcina pasteurii (OD600=1.5) and 6 cycles of 0.5 M urea-CaCl2. Optimal 0.4% PP fibers raised UCS from 1.12 MPa (unreinforced) to 2.48 MPa and CaCO3 from 8.2% to 10.6%, shifting failure from brittle to ductile. At 0.8% fibers, clumping caused inlet clogging and UCS fell to 1.65 MPa."
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "elm_relevant": True,
                "reject_reason": "",
                "domain_summary": "Adding 0.4% (w/w) 12 mm polypropylene fibers to Sporosarcina pasteurii MICP sand columns (0.5 M urea-CaCl2, 6 cycles) doubles UCS from 1.12 to 2.48 MPa via fiber-bridged calcite bonding, whereas 0.8% fibers cause clumping and inlet clogging.",
                "context_qa": [
                    {
                        "task_type": "method_formulation",
                        "q": "Specify the fiber loading, bacterial inoculum, and cementation cycling protocol that achieved 2.48 MPa UCS in silica sand.",
                        "a": "Silica sand was blended with 0.4% (w/w) 12 mm polypropylene fibers, inoculated with Sporosarcina pasteurii at OD600 = 1.5, and treated with 6 injection cycles of 0.5 M urea-CaCl2 cementation solution, yielding 10.6% CaCO3 and 2.48 MPa UCS.",
                    },
                    {
                        "task_type": "multiple_choice_cot",
                        "q": "Which mechanism explains why increasing PP fiber content from 0.4% to 0.8% (w/w) reduced MICP sand UCS from 2.48 MPa to 1.65 MPa? Options: A) Urease inhibition by polypropylene; B) Fiber clumping that triggered inlet clogging and uneven cementation; C) Complete dissolution of calcite crystals; D) Excessive sand dilution lowering initial density.",
                        "a": "Step 1: At 0.4% PP fibers, dispersed fibers bridged calcite bonds and boosted CaCO3 to 10.6% (UCS 2.48 MPa). Step 2: At 0.8%, fibers clumped together, obstructing reagent flow at the inlet and causing heterogeneous cementation that dropped UCS to 1.65 MPa. Answer: B",
                    },
                    {
                        "task_type": "cot_reasoning",
                        "q": "Calculate the percentage increase in UCS and absolute gain in CaCO3 content when moving from unreinforced MICP sand to the optimal 0.4% PP fiber formulation, and link these to the failure mode transition.",
                        "a": "UCS rose from 1.12 MPa to 2.48 MPa, an increase of 1.36 MPa (+121.4%), while CaCO3 content increased by 2.4 percentage points (8.2% to 10.6%). The extra calcite nucleated along dispersed 12 mm fibers, bridging interparticle cracks and converting sudden brittle fracture into ductile post-peak deformation.",
                    },
                ],
                "closed_book_qa": [
                    {
                        "task_type": "mechanism_causality",
                        "q": "Explain the microstructural mechanism by which dispersed synthetic microfibers shift Sporosarcina pasteurii biocemented sand from brittle to ductile failure.",
                        "a": "Dispersed microfibers anchor ureolytic bacteria and nucleate CaCO3 coatings that interlock with adjacent sand grains. Once brittle interparticle calcite bonds crack under stress, the mineralized fibers bridge the fracture plane and carry tensile load via interfacial pull-out friction, sustaining post-peak residual strength.",
                    },
                    {
                        "task_type": "design_principle",
                        "q": "When designing fiber-reinforced MICP biocementation columns, which percolation constraint sets the upper bound on synthetic fiber dosage?",
                        "a": "Fiber dosage must stay below the entanglement threshold where clumping reduces pore-throat connectivity near the injection port. Exceeding this limit traps early CaCO3 precipitates at the inlet, blocking reagent perfusion and creating poorly cemented interior zones despite higher nominal reinforcement.",
                    },
                ],
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": (
            "DOMAIN: health_scilit\nPAPER:\n"
            "# Physicochemical Properties, Sensory Acceptability, and Lactobacillus casei Survival in Low-Fat Stirred Yogurt Supplemented with Tragacanth Gum\n"
            "Low-fat cow milk yogurt inoculated with L. casei was supplemented with 0.05-0.5% tragacanth gum and stored at 4 C for 21 days. Gum addition reduced whey syneresis, raised apparent viscosity, maintained L. casei above 8.5 log CFU/g, and improved panelist texture and overall sensory scores."
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "elm_relevant": False,
                "reject_reason": "Retail dairy/food sensory and shelf-life study using gum as a food thickener without an engineered living material scaffold or cell encapsulation shell.",
                "domain_summary": "",
                "context_qa": [],
                "closed_book_qa": [],
            },
            ensure_ascii=False,
        ),
    },
]


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly parse a JSON object from LLM output."""
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Find outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def sanitize_qa_result(obj: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """Validate and clean synthesized LMOps JSON payload."""
    elm_rel = bool(obj.get("elm_relevant", True))
    rej_reason = CJK_RE.sub("", str(obj.get("reject_reason") or "")).strip()
    if not elm_rel:
        return (
            True,
            {
                "elm_relevant": False,
                "reject_reason": rej_reason or "non_elm_domain",
                "domain_summary": "",
                "context_qa": [],
                "closed_book_qa": [],
            },
            "rejected_non_elm",
        )

    summary = CJK_RE.sub("", str(obj.get("domain_summary") or "")).strip()
    raw_ctx = obj.get("context_qa") if isinstance(obj.get("context_qa"), list) else []
    raw_cb = (
        obj.get("closed_book_qa") if isinstance(obj.get("closed_book_qa"), list) else []
    )

    clean_ctx: List[Dict[str, str]] = []
    clean_cb: List[Dict[str, str]] = []
    seen_q: Set[str] = set()

    def _clean_pair(item: Any, default_type: str) -> Optional[Dict[str, str]]:
        if not isinstance(item, dict):
            return None
        q = re.sub(
            r"\s+",
            " ",
            CJK_RE.sub("", str(item.get("q") or item.get("question") or "")),
        ).strip()
        a = re.sub(
            r"\s+", " ", CJK_RE.sub("", str(item.get("a") or item.get("answer") or ""))
        ).strip()
        tt = str(item.get("task_type") or default_type).strip().lower()
        if len(q) < 25 or len(a) < 55:
            return None
        qkey = re.sub(r"[^a-z0-9]+", "", q.lower())[:80]
        if qkey in seen_q:
            return None
        seen_q.add(qkey)
        return {"task_type": tt, "q": q, "a": a}

    for it in raw_ctx:
        p = _clean_pair(it, "reading_comprehension")
        if p:
            clean_ctx.append(p)

    for it in raw_cb:
        p = _clean_pair(it, "mechanism_causality")
        if not p:
            continue
        # Enforce strict self-containment: if closed-book QA leaks back-reference, demote to context_qa
        if BACKREF_RE.search(p["q"]) or BACKREF_RE.search(p["a"]):
            p["task_type"] = "comparative_attribution"
            clean_ctx.append(p)
        else:
            clean_cb.append(p)

    total_qa = len(clean_ctx) + len(clean_cb)
    if total_qa < 2:
        return False, {}, f"too_few_valid_qa ({total_qa})"

    return (
        True,
        {
            "elm_relevant": True,
            "reject_reason": "",
            "domain_summary": summary,
            "context_qa": clean_ctx[:4],
            "closed_book_qa": clean_cb[:3],
        },
        "ok",
    )


def call_llm(
    slot: Dict[str, Any], domain: str, digest: str, max_tokens: int = 1200
) -> Tuple[bool, str, float, Dict[str, Any]]:
    t0 = time.time()
    user_msg = f"DOMAIN: {domain}\nPAPER:\n{digest[:5600]}"
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + FEW_SHOT_MESSAGES
        + [{"role": "user", "content": user_msg}]
    )
    payload = {
        "model": slot["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.35,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        slot["endpoint"],
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {slot['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=slot.get("timeout", 240)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"].get("content") or ""
        usage = body.get("usage") or {}
        return True, content, round(time.time() - t0, 2), usage
    except Exception as e:
        return False, str(e), round(time.time() - t0, 2), {}


if __name__ == "__main__":
    for row in map(json.loads, sys.stdin):
        ok, s, *_ = call_llm(slot(), row["domain"], row["digest"])
        if not ok:
            raise RuntimeError("backend failed")
        valid, result, reason = sanitize_qa_result(extract_json_object(s) or {})
        print(
            json.dumps(
                dict(
                    doc_id=row["doc_id"],
                    doi=row["doi"],
                    model=slot()["model"],
                    ok=valid,
                    result=result,
                    reason=reason,
                )
            ),
            flush=True,
        )
