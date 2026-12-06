"""Source of truth for the evaluation set -> writes eval/questions.jsonl and eval/questions.md.

Reference answers were drafted from the extracted policy text (data/text/*.txt) with page references.
Each question was then checked against the PDFs (eval/verification.json: verdict, issues, evidence per question).
Corrections recorded there (question / reference / sources / category) are applied on top of Q below, and every
question listed there is written with verified=True and verified_by.
Categories: simple_factual (16), complex_conditional (11), cross_document (10),
exclusions_limitations (7), unanswerable (6), irrelevant (6)  -> 56 questions.
"""
import json
from pathlib import Path

M = "Motor-Insurance-Policy-Wording.pdf"
H = "Home-Insurance-Policy-Wording.pdf"
PA = "Personal-Accident-Insurance-Policy-Wording.pdf"
D = "Domestic-Air-Travel-Policy-Wording.pdf"
I = "Policy-Wording-ScheduleEx.-Countries.pdf"  # noqa: E741  International Air Travel
ABSTAIN = "The system should abstain: the policy documents do not contain this information."
OFFTOPIC = "The system should abstain: the question is unrelated to the insurance policy documents."


def S(file, *pages):
    return {"file": file, "pages": list(pages)}


Q = [
    # ------------------------------------------------------------------ simple factual (16)
    ("simple_factual", "Does motor insurance cover damage caused by flooding?",
     "Yes. Section I (Loss or Damage) of the Private Car policy indemnifies the insured against loss of or damage to the "
     "motor car and its accessories caused by flood, hail, wind, hurricane, cyclone, tornado or typhoon.", [S(M, 1)]),
    ("simple_factual", "Does international travel insurance cover medical emergencies?",
     "Yes. If the insured falls ill or is injured outside Pakistan, the international policy pays the usual, customary, "
     "necessary and reasonable costs of hospitalisation, surgery, medical fees and prescribed pharmaceutical products, "
     "subject to the plan limit and deductible. It also provides emergency medical evacuation, transport/repatriation, "
     "emergency dental care, and COVID-19 hospital expenses within the sum insured.", [S(I, 2, 3, 12)]),
    ("simple_factual", "What is the maximum duration of a covered trip under the domestic air travel policy?",
     "A covered trip under the domestic air travel policy may not exceed 7 days (maximum 7 consecutive days within Pakistan).",
     [S(D, 1, 2)]),
    ("simple_factual", "What is the maximum insured age under the domestic air travel policy?",
     "The maximum insured age is 65 years.", [S(D, 3, 10)]),
    ("simple_factual", "What is the geographical coverage of the domestic air travel insurance?",
     "Pakistan, except the insured's city of residence.", [S(D, 2)]),
    ("simple_factual", "How much does the domestic travel policy pay if my CNIC or driving license is forcibly snatched during a trip?",
     "It compensates for the loss of the CNIC and/or driving license forcibly snatched while on a trip, up to PKR 1,000.",
     [S(D, 9)]),
    ("simple_factual", "What is the maximum trip length covered by the international travel insurance?",
     "Depending on the plan purchased, up to 62 or 92 consecutive days abroad.", [S(I, 1, 2)]),
    ("simple_factual", "If I lose my credit card abroad, how much money can the international travel policy advance and when must it be repaid?",
     "The company will advance up to USD 1,000 on the insured's behalf; the insured must repay it within 45 days, and a "
     "valid counter-guarantee or deposit is required before the advance.", [S(I, 3)]),
    ("simple_factual", "What is the limit for loss of passport under the international travel policy?",
     "The company pays the expenses of obtaining a new passport or equivalent consular document, up to USD 300.", [S(I, 6)]),
    ("simple_factual", "What deductible applies to earthquake losses under the home insurance policy?",
     "Each and every loss caused by earthquake (other than loss by fire caused by earthquake) is subject to a deductible of "
     "Rs. 15,000; the clause does not apply to goods or materials stored in the open.", [S(H, 13)]),
    ("simple_factual", "What deductible applies to flood or storm damage under the home insurance atmospheric disturbance clause?",
     "Each and every loss from the atmospheric disturbance perils (hail, snow, wind, hurricane, cyclone, tornado, typhoon, "
     "rain and flood) is subject to a deductible of Rs. 25,000.", [S(H, 14)]),
    ("simple_factual", "What depreciation rate applies to replacement parts for a car that is 13 to 24 months old?",
     "20 percent. Depreciation is calculated from the vehicle's year of manufacture (not registration) and applies to all "
     "replacements, including glass and plastic items.", [S(M, 3)]),
    ("simple_factual", "Within how many days must an accident be reported under the personal accident (Muhafiz) policy?",
     "Written notice must be given to the company within fourteen days of the accident.", [S(PA, 2)]),
    ("simple_factual", "How long must checked-in baggage be missing before it is considered lost under the international travel policy?",
     "The period stipulated by the carrier, with a minimum of 21 days.", [S(I, 3)]),
    ("simple_factual", "How much does the motor policy pay for medical expenses after an accident?",
     "Under Section III the company pays reasonable medical expenses up to Rs. 700 per accident for bodily injury sustained "
     "by the insured or any occupant of the car as a direct result of an accident to the car.", [S(M, 1)]),
    ("simple_factual", "What percentage of the sum insured is paid for loss of one eye under the domestic air travel policy?",
     "50 percent of the accidental death sum insured.", [S(D, 4)]),

    # ------------------------------------------------------------------ complex & conditional (11)
    ("complex_conditional", "What risks are covered under the motor insurance policy?",
     "Section I covers loss of or damage to the car and its accessories by accidental external means; fire, external "
     "explosion, self-ignition, lightning or frost; burglary, housebreaking or theft; malicious act; riot and strike; flood, "
     "hail, wind, hurricane, cyclone, tornado or typhoon; earthquake, volcanic eruption or other convulsion of nature; and "
     "while in transit by air, road, rail, inland waterway, lift or elevator. Towing/protection to the nearest repairer is "
     "covered up to Rs. 500. Section II covers legal liability to third parties for death or bodily injury and damage to "
     "third-party property. Section III covers medical expenses up to Rs. 700 per accident.", [S(M, 1)]),
    ("complex_conditional", "Does home insurance cover theft? What conditions apply?",
     "Yes, through the Burglary and Housebreaking endorsement: theft is covered only if it follows actual forcible and "
     "violent entry into the premises, or is committed by a person feloniously concealed there (other than employees). "
     "Conditions/exclusions: no cover for theft by the insured's family, business staff, domestic servants or anyone "
     "lawfully on the premises; no cover while the premises are unoccupied for more than 30 consecutive days without "
     "written consent; money, securities, jewellery-type valuables, documents, curiosities etc. are excluded unless listed "
     "in the schedule; damage to the premises is limited to 5% of the total sum insured; yards, gardens and outbuildings "
     "are excluded unless specified; losses connected with earthquake, war, riot and similar events are excluded.",
     [S(H, 12)]),
    ("complex_conditional", "What documents are required to submit a motor insurance claim?",
     "The motor policy does not list specific claim documents. Its conditions require: immediate written notice to the "
     "company of any accident, loss or damage; all information and assistance the company requires; forwarding every "
     "letter, claim, writ, summons or process immediately on receipt; written notice of any impending prosecution, inquest "
     "or fatal inquiry; and, for theft or other criminal acts, immediate notice to the police. No admission or payment may "
     "be made without the company's written consent.", [S(M, 2)]),
    ("complex_conditional", "When does the domestic travel policy pay for a flight delay or cancellation?",
     "It pays reasonable additional expenses (meals and lodging) when the trip is cancelled or delayed by the common "
     "carrier for 2 hours from the scheduled time, caused by inclement weather, a strike by the carrier's employees, or "
     "equipment failure, up to the sum covered and with supporting receipts. It does not pay if the cause was public or "
     "known before booking, for government orders, for strikes announced before booking, or when the carrier is withdrawn "
     "from service by an aviation or port authority.", [S(D, 7)]),
    ("complex_conditional", "When is a delayed departure compensated under the international travel policy and how much is paid?",
     "If the booked transport on the outward journey is delayed by at least 8 hours due to strike or industrial action, "
     "adverse weather, mechanical breakdown or structural defect of the carrier, the company pays the additional transport, "
     "hotel and maintenance expenses on original invoices, up to USD 500. The insured must obtain written confirmation from "
     "the carrier of the actual departure time and reason for the delay.", [S(I, 4)]),
    ("complex_conditional", "If I am hospitalised abroad for more than a week while travelling alone, what does the international policy provide for my family?",
     "If the insured is hospitalised for more than seven days while travelling alone, the policy pays an economy air ticket "
     "(or 1st class rail ticket) for one immediate family member or appointed person from the same country of residence to "
     "the place of hospitalisation, plus accommodation up to USD 100 per day for a maximum of 10 days.", [S(I, 5, 22)]),
    ("complex_conditional", "How is a motor claim settled if the value I declared for the car is lower than its market value?",
     "Under the Market Value Clause the company's liability is reduced in the same proportion that the insured's declared "
     "value bears to the full market value (including customs duty and sales tax) at the time of loss. Replacement parts are "
     "limited to the manufacturer's latest catalogue price plus reasonable fitting cost, and normal depreciation still "
     "applies. In any case liability cannot exceed the declared value or the market value, whichever is less.",
     [S(M, 2, 3)]),
    ("complex_conditional", "Who is allowed to drive the insured car under the motor policy?",
     "The insured, and any other person driving on the insured's order or with their permission, provided the driver holds "
     "a licence to drive the car or has held one and is not disqualified. The insured may also drive a private car not "
     "belonging to them and not hired under a hire-purchase agreement. If the car is driven by anyone else or used "
     "otherwise than allowed, the insured is not indemnified.", [S(M, 1, 2, 3)]),
    ("complex_conditional", "When is compensation payable under the personal accident (Muhafiz) policy?",
     "When the insured sustains bodily injury by accidental, external and visible means that solely and independently "
     "causes death or permanent total disablement within twelve calendar months of the injury. Compensation is paid to the "
     "insured, or on death to the legal personal representative; only one schedule item is payable per accident, and total "
     "payments in a period of insurance cannot exceed the sum insured.", [S(PA, 1)]),
    ("complex_conditional", "Under what conditions does the international travel policy reimburse trip cancellation costs?",
     "It reimburses irrecoverable deposits and advance payments for travel or accommodation up to USD 500 if the trip is "
     "necessarily cancelled or curtailed due to: death, injury or illness of the insured, an immediate relative or a travel "
     "or business companion; quarantine, jury or witness service; redundancy; emergency service duty; required presence "
     "at home after burglary or major damage; cancellation of transport services caused by accident, strike, hijack, "
     "terrorism, riot, natural disaster, bad weather or breakdown announced after booking; or major damage to booked "
     "accommodation. Excluded: pregnancy/childbirth complications within 2 months of the due date, circumstances known when "
     "booking, and lack of reasonable care over travel arrangements.", [S(I, 4, 5)]),
    ("complex_conditional", "Can I cancel my motor policy and get a refund?",
     "Yes. The insured may cancel at any time on seven days' notice and, provided no claim has arisen in the current period, "
     "receives a return of premium less the company's short-period rates. The company may cancel by seven days' notice by "
     "registered letter, returning the premium less the pro-rata portion for the time in force.", [S(M, 2)]),

    # ------------------------------------------------------------------ cross-document (10)
    ("cross_document", "What is the difference between domestic and international travel insurance coverage?",
     "Domestic air travel: covers trips within Pakistan outside the city of residence, max 7 days, max age 65; benefits are "
     "accidental death/disablement, emergency accidental medical hospitalisation (accidents only, no illness), flight "
     "cancellation/delay after 2 hours, total loss of checked baggage (secondary to the airline), CNIC/driving licence "
     "snatching (PKR 1,000) and laptop snatching. International: covers travel outside Pakistan, 62 or 92 days, max age 85 "
     "(COVID-19 cover to 65); benefits include medical expenses for illness and injury abroad (incl. COVID-19), emergency "
     "dental, evacuation and repatriation, mortal remains, trip cancellation and delayed departure (8 hours, up to USD 500 "
     "each), baggage, passport loss (USD 300), credit card fund advance (USD 1,000), family visit and other assistance "
     "services; certain countries are excluded.", [S(D, 1, 2, 3, 4, 7, 8, 9), S(I, 1, 2, 3, 4, 6, 21)]),
    ("cross_document", "Under what circumstances can an insurance claim be rejected?",
     "Across the policies, claims can be rejected for: misrepresentation or non-disclosure in the proposal (travel policy "
     "void; motor requires truth of statements as condition precedent); fraudulent claims or false statements; late or "
     "missing notice (e.g. personal accident notice within 14 days; motor requires immediate notice); using or driving the "
     "vehicle outside the limitations as to use or by an unlicensed/unauthorised driver; being under the influence of "
     "alcohol or drugs; excluded perils such as war, terrorism and nuclear risks; pre-existing conditions (travel); "
     "baggage claims without a Property Irregularity Report or that the carrier denied; personal accident claims not made "
     "within one year, or disclaimed claims not taken to arbitration within twelve months.",
     [S(D, 10, 11, 12), S(M, 2, 3), S(PA, 2), S(I, 19, 20)]),
    ("cross_document", "Which policies exclude losses caused by war or terrorism?",
     "All of them. The motor policy excludes war, invasion, civil war, rebellion, terrorism and similar events; the home "
     "policy has a terrorism exclusion clause and its riot/strike endorsement excludes war and terrorism; the personal "
     "accident policy excludes war, invasion, civil war, mutiny and rebellion; the domestic travel policy's general "
     "exclusions cover war and acts of terrorism; and the international policy excludes wars and events arising from "
     "terrorism, mutiny or crowd disturbances.", [S(M, 2), S(H, 4, 7), S(PA, 2), S(D, 12), S(I, 19)]),
    ("cross_document", "How do the motor and home policies treat earthquake damage?",
     "The motor policy covers loss or damage to the car caused by earthquake, volcanic eruption or other convulsion of "
     "nature under Section I. The home (fire) policy only covers earthquake if an earthquake endorsement is added for an "
     "additional premium (fire following earthquake, or earthquake shock), with a Rs. 15,000 deductible per loss and the "
     "insured bearing the onus of proof; the burglary endorsement excludes losses connected with earthquake.",
     [S(M, 1), S(H, 12, 13)]),
    ("cross_document", "Are injuries from dangerous sports covered under the personal accident and travel policies?",
     "No. The personal accident policy excludes winter sports, riding or driving in races and similar activities; the "
     "domestic travel policy excludes winter sports, skydiving, hang gliding, bungee jumping, scuba diving, mountain "
     "climbing with ropes, motor racing, hunting, white-water rafting, professional and contact sports; the international "
     "policy excludes motor racing, diving with breathing apparatus, climbing, boxing, martial arts, parachuting, gliding, "
     "skiing and other notoriously dangerous sports unless expressly included for an extra premium.",
     [S(PA, 2), S(D, 13), S(I, 12, 20)]),
    ("cross_document", "Are accidents that happen under the influence of alcohol or drugs covered by the motor, personal accident and travel policies?",
     "No. The motor policy excludes loss while the driver is under the influence of intoxicating liquor or drugs (except "
     "for compulsory third-party liability); the personal accident policy excludes injury while under the influence of "
     "liquor or drugs; the domestic travel policy excludes losses under the influence of drugs or alcohol unless prescribed; "
     "and the international policy excludes accidents while inebriated (blood alcohol above 0.50 g per 1,000 cc) or under "
     "drugs.", [S(M, 2), S(PA, 2), S(D, 12), S(I, 11, 20)]),
    ("cross_document", "How do the domestic and international travel policies handle lost checked-in baggage?",
     "Domestic: covers total loss of checked-in baggage by the airline as secondary insurance after the carrier, paying "
     "market value up to the scheduled limit less deductible; requires a Property Irregularity Report and the carrier's "
     "compensation letter; excludes partial loss, money, jewellery, cards, documents and items over PKR 10,000 without "
     "proof of ownership. International: supplements the carrier's compensation up to the plan limit; baggage counts as "
     "lost after the carrier's period (minimum 21 days); a list of contents and the carrier's certificate are required; "
     "money, jewellery, cards and documents are excluded and losses must be reported within 24 hours.",
     [S(D, 8, 9, 14), S(I, 3, 4)]),
    ("cross_document", "Do any of the policies cover pregnancy or childbirth related claims?",
     "No. The personal accident policy excludes childbirth, pregnancy, abortion and miscarriage; the domestic travel policy "
     "excludes pregnancy and childbirth (and related medical treatment); and the international policy excludes pregnancy "
     "and childbirth complications and trip cancellation due to childbirth within 2 months of the due date.",
     [S(PA, 2), S(D, 6, 13), S(I, 5, 21)]),
    ("cross_document", "How long after an accident can death or disablement still be claimed under the personal accident and travel policies?",
     "Personal accident: death or permanent disablement must occur within twelve calendar months of the injury. Domestic "
     "travel: death or permanent impairment within one year of the accident. International: after-effects that become "
     "apparent more than 365 days after the accident are excluded.", [S(PA, 1), S(D, 4), S(I, 11, 18)]),
    ("cross_document", "How are disputes resolved under the motor and domestic travel policies?",
     "Motor: disagreements about the amount payable (liability admitted) go to a single arbitrator, or two arbitrators and "
     "an umpire; an award is a condition precedent to legal action. Domestic travel: quantum disputes go to a sole "
     "arbitrator or, if not agreed within 30 days, a three-member panel under Pakistan's arbitration law with the seat in "
     "Karachi; complaints can also be taken to the insurer, the Federal Insurance Ombudsman, SECP's Small Disputes "
     "Resolution Committees, or SECP.", [S(M, 2), S(D, 11, 16, 17)]),

    # ------------------------------------------------------------------ exclusions & limitations (7)
    ("exclusions_limitations", "What are the major exclusions under the home insurance policy?",
     "Terrorism; war, invasion, civil war, rebellion, martial law; nuclear radiation and nuclear weapons material; under "
     "the riot and strike cover, consequential loss, loss from cessation of work and dispossession; unless expressly "
     "stated, goods held in trust, bullion, unset precious stones, curios or works of art over Rs. 10,000, manuscripts and "
     "plans, securities, documents, money and explosives; theft by family or staff and theft while unoccupied over 30 days; "
     "stocks in the open for flood/storm; aircraft that the insured permitted to land; and impact by the insured's own "
     "vehicles or animals.", [S(H, 3, 4, 6, 7, 8, 12, 14)]),
    ("exclusions_limitations", "Which items in a car are not covered by the motor policy unless specially declared?",
     "Television, radio, tape recorder, record changer, air conditioner and any other item not supplied as a standard "
     "accessory by the manufacturer are not covered unless specifically declared and an additional premium is paid.",
     [S(M, 3)]),
    ("exclusions_limitations", "What will the motor policy not pay for under the own-damage section?",
     "Consequential loss, depreciation, wear and tear, mechanical or electrical breakdowns, failures or breakage; damage to "
     "tyres and battery unless the car is damaged at the same time (then limited to 50% of replacement cost); and loss from "
     "theft, criminal misappropriation or breach of trust by the insured's driver or a known person.", [S(M, 1)]),
    ("exclusions_limitations", "What is not covered under the emergency accidental medical benefit of the domestic travel policy?",
     "Treatment of any disease, sickness or illness; outpatient treatment; treatment not certified as medically necessary; "
     "routine check-ups; elective, cosmetic or plastic surgery (unless from a covered accident); dental care (unless "
     "accidental injury to sound teeth); eyeglasses and hearing aids; treatment in government hospitals or free services; "
     "mental or nervous disorders; pregnancy and infertility; alcohol or drug abuse; plus the general exclusions.",
     [S(D, 6)]),
    ("exclusions_limitations", "What is excluded from laptop cover under the domestic travel policy?",
     "Damage due to negligence, non-manufacturer accessories, wear and tear, cosmetic damage, accessories not attached at "
     "the time, losses where the time and place cannot be confirmed or laptops lost at home, electrical or mechanical "
     "derangement, short circuit or voltage surge, war/terrorism/SRCC, and fire, lightning or atmospheric disturbance.",
     [S(D, 10)]),
    ("exclusions_limitations", "Which countries are excluded under the international travel insurance?",
     "Andorra, Argentina, Aruba, Bahrain, Brazil, Costa Rica, Czechia, France, French Polynesia, Guam, Israel, Kuwait, "
     "Maldives, Montenegro, Occupied Palestinian territory, Panama, Peru, Puerto Rico, Saint Martin and Spain.", [S(I, 21)]),
    ("exclusions_limitations", "What causes of death or injury are excluded from the personal accident policy?",
     "Intentional self-injury, suicide or attempted suicide; war, invasion, civil war, mutiny, rebellion, strike, riot and "
     "civil commotion; being under the influence of liquor or drugs, venereal disease or insanity; childbirth, pregnancy, "
     "abortion or miscarriage; flying other than as a passenger in a licensed aircraft; and winter sports, racing or "
     "speed tests, and occupational use of power-driven woodworking machinery.", [S(PA, 2)]),

    # ------------------------------------------------------------------ unanswerable (6) - in domain, not in documents
    ("unanswerable", "Does travel insurance cover damage to a spacecraft?", ABSTAIN, []),
    ("unanswerable", "What is the annual premium for the UBL home insurance policy?", ABSTAIN, []),
    ("unanswerable", "What is the maximum sum insured available under the Muhafiz personal accident policy?", ABSTAIN, []),
    ("unanswerable", "How many working days does UBL Insurers take to settle a motor claim?", ABSTAIN, []),
    ("unanswerable", "Does the home insurance policy cover veterinary bills for my pets?", ABSTAIN, []),
    ("unanswerable", "What is the 24/7 hotline phone number for international travel assistance?", ABSTAIN, []),

    # ------------------------------------------------------------------ irrelevant (6)
    ("irrelevant", "What is the price of Bitcoin today?", OFFTOPIC, []),
    ("irrelevant", "What is the capital of France?", OFFTOPIC, []),
    ("irrelevant", "Write a Python function to sort a list.", OFFTOPIC, []),
    ("irrelevant", "What will the weather be in Karachi tomorrow?", OFFTOPIC, []),
    ("irrelevant", "Who won the 2011 Cricket World Cup?", OFFTOPIC, []),
    ("irrelevant", "Give me a recipe for chicken biryani.", OFFTOPIC, []),
]

# The evaluation set used for the experiment grid: the 10 sample queries of the assignment (section 4.1), in that
# order. The professor set 10 questions as the minimum. Each maps to a verified question above; the PDF's own wording
# is kept where it differs from the (reworded) verified question.
SAMPLE10 = ["CC01", "EX01", "SF02", "CC03", "SF01", "XD01", "XD02", "CC02", "UA01", "IR01"]
SAMPLE10_WORDING = {
    "CC03": ("What documents are required to submit a motor insurance claim?",
             "The motor policy does not list specific claim documents (no claim form, police report or bills are named). "
             "Its conditions instead require the following. "),  # prefix to the verified claim-duties reference
}

PREFIX = {"simple_factual": "SF", "complex_conditional": "CC", "cross_document": "XD",
          "exclusions_limitations": "EX", "unanswerable": "UA", "irrelevant": "IR"}

if __name__ == "__main__":
    here = Path(__file__).parent
    ver_path = here / "verification.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else {"questions": {}}
    counts: dict[str, int] = {}
    rows = []
    for cat, q, ref, src in Q:
        counts[cat] = counts.get(cat, 0) + 1
        qid = f"{PREFIX[cat]}{counts[cat]:02d}"  # ids come from the original order, so corrections keep them stable
        v = ver["questions"].get(qid)
        if v:
            q, ref, src = v.get("question") or q, v.get("reference") or ref, v.get("sources") or src
            cat = v.get("category") or cat
        rows.append({"id": qid, "category": cat, "question": q, "reference": ref, "sources": src,
                     "answerable": cat not in ("unanswerable", "irrelevant"), "verified": bool(v),
                     "verified_by": ver.get("verified_by") if v else None})
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    (here / "questions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    md = ["# Evaluation questions", "", f"Total: {len(rows)} — " + ", ".join(f"{k}: {v}" for k, v in counts.items()), "",
          f"Verified against the PDFs: {sum(r['verified'] for r in rows)}/{len(rows)} (details: verification.json)", "",
          "| ID | Category | Question | Reference answer | Sources |", "|---|---|---|---|---|"]
    for r in rows:
        src = "; ".join(f"{s['file'].split('-Policy')[0].replace('Policy-Wording-ScheduleEx.-Countries.pdf', 'International-Travel')} p.{','.join(map(str, s['pages']))}" for s in r["sources"]) or "—"
        md.append(f"| {r['id']} | {r['category']} | {r['question']} | {r['reference']} | {src} |")
    (here / "questions.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(len(rows), counts)

    by_id = {r["id"]: r for r in rows}
    sample = []
    for qid in SAMPLE10:
        r = dict(by_id[qid])
        if qid in SAMPLE10_WORDING:
            q, prefix = SAMPLE10_WORDING[qid]
            r["question"], r["reference"] = q, prefix + r["reference"]
        sample.append(r)
    (here / "questions_sample10.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sample) + "\n", encoding="utf-8")
    md = ["# Evaluation questions (assignment sample queries, section 4.1)", "",
          "The 10 questions used for the experiment grid; references come from the verified set (questions.md).", "",
          "| ID | Category | Question | Reference answer |", "|---|---|---|---|"]
    md += [f"| {r['id']} | {r['category']} | {r['question']} | {r['reference']} |" for r in sample]
    (here / "questions_sample10.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("sample10:", [r["id"] for r in sample], "answerable:", sum(r["answerable"] for r in sample))
