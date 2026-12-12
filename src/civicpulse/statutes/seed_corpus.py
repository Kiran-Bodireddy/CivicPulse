"""Curated core Indian statutory sections for Rental & Employment Agreements.

Covers Central Acts from India Code + Model Tenancy Act, 2021 (Central-Model).
This provides an immediately usable, verifiable baseline corpus and can be
extended by ingesting full Bare Act PDFs into `data/raw_statutes/`.
"""

from __future__ import annotations

import json
from pathlib import Path

from civicpulse.config import STATUTES_JSONL
from civicpulse.schemas import StatuteSection

_SEED_DATA: list[dict] = [
    # --- Indian Contract Act, 1872 ---
    {
        "id": "ica_1872_s10",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "10",
        "title": "What agreements are contracts",
        "text": (
            "All agreements are contracts if they are made by the free consent of parties "
            "competent to contract, for a lawful consideration and with a lawful object, "
            "and are not hereby expressly declared to be void."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["free consent", "lawful consideration", "lawful object", "void"],
    },
    {
        "id": "ica_1872_s14_16",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "14-16",
        "title": "Free consent and undue influence",
        "text": (
            "Consent is free when not caused by coercion, undue influence, fraud, "
            "misrepresentation, or mistake. Where one party holds a real or apparent "
            "authority over the other and uses that position to obtain an unfair advantage, "
            "the contract may be voidable at the option of the party whose consent was so caused."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["coercion", "undue influence", "unfair advantage", "voidable"],
    },
    {
        "id": "ica_1872_s23",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "23",
        "title": "What considerations and objects are lawful, and what not",
        "text": (
            "The consideration or object of an agreement is unlawful if it is forbidden by law, "
            "defeats the provisions of any law, is fraudulent, involves injury to person or "
            "property of another, or is regarded by the Court as immoral or opposed to public policy. "
            "Every agreement of which the object or consideration is unlawful is void."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["unlawful", "public policy", "void", "forbidden by law"],
    },
    {
        "id": "ica_1872_s27",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "27",
        "title": "Agreement in restraint of trade, void",
        "text": (
            "Every agreement by which any one is restrained from exercising a lawful profession, "
            "trade or business of any kind, is to that extent void. Under Indian jurisprudence, "
            "post-termination non-compete restrictions preventing an ex-employee from joining a "
            "competitor or practicing their trade after employment ends are void and unenforceable, "
            "whereas exclusivity obligations during the subsistence of active employment are generally valid."
        ),
        "jurisdiction": "Central",
        "domains": ["employment", "general"],
        "keywords": ["non-compete", "restraint of trade", "post-employment", "competitor", "void", "moonlighting"],
    },
    {
        "id": "ica_1872_s28",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "28",
        "title": "Agreements in restraint of legal proceedings, void",
        "text": (
            "Every agreement by which any party is restricted absolutely from enforcing rights "
            "under or in respect of any contract by usual legal proceedings in ordinary tribunals, "
            "or which limits the time within which he may thus enforce his rights, or extinguishes "
            "rights on expiry of a specified period shorter than statutory limitation, is void to that extent."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["legal proceedings", "waive right to sue", "court bar", "limitation period", "void"],
    },
    {
        "id": "ica_1872_s73",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "73",
        "title": "Compensation for loss or damage caused by breach of contract",
        "text": (
            "When a contract has been broken, the party who suffers by such breach is entitled "
            "to receive compensation for any loss or damage which naturally arose in the usual "
            "course of things from such breach, or which the parties knew to be likely to result. "
            "Compensation is not given for any remote or indirect loss or damage."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["breach", "damages", "compensation", "remote loss"],
    },
    {
        "id": "ica_1872_s74",
        "act": "Indian Contract Act, 1872",
        "year": 1872,
        "section": "74",
        "title": "Compensation for breach of contract where penalty stipulated for",
        "text": (
            "When a contract names a sum to be paid in case of breach or contains any other "
            "stipulation by way of penalty, the party complaining of the breach is entitled to "
            "receive reasonable compensation not exceeding the amount so named. Arbitrary or "
            "unconscionable penalties—such as inflated employment training bonds disconnected from "
            "actual quantifiable training costs, or disproportionate forfeiture—are not enforced as penalties."
        ),
        "jurisdiction": "Central",
        "domains": ["employment", "rental", "general"],
        "keywords": ["penalty", "liquidated damages", "training bond", "forfeiture", "reasonable compensation", "bond"],
    },
    # --- Transfer of Property Act, 1882 ---
    {
        "id": "topa_1882_s105",
        "act": "Transfer of Property Act, 1882",
        "year": 1882,
        "section": "105",
        "title": "Lease defined",
        "text": (
            "A lease of immovable property is a transfer of a right to enjoy such property, "
            "made for a certain time, express or implied, or in perpetuity, in consideration of "
            "a price paid or promised, or of money, a share of crops, service or any other thing of value."
        ),
        "jurisdiction": "Central",
        "domains": ["rental"],
        "keywords": ["lease", "lessor", "lessee", "immovable property", "rent"],
    },
    {
        "id": "topa_1882_s106",
        "act": "Transfer of Property Act, 1882",
        "year": 1882,
        "section": "106",
        "title": "Duration of certain leases in absence of written contract or local usage",
        "text": (
            "In the absence of a contract or local law or usage to the contrary, a lease of "
            "immovable property for agricultural or manufacturing purposes is deemed year-to-year "
            "terminable by six months' notice, and a lease for any other purpose (including residential) "
            "is deemed month-to-month terminable by fifteen days' notice in writing."
        ),
        "jurisdiction": "Central",
        "domains": ["rental"],
        "keywords": ["notice period", "termination", "fifteen days", "month to month", "eviction notice"],
    },
    {
        "id": "topa_1882_s107",
        "act": "Transfer of Property Act, 1882",
        "year": 1882,
        "section": "107",
        "title": "Leases how made",
        "text": (
            "A lease of immovable property from year to year, or for any term exceeding one year, "
            "or reserving a yearly rent, can be made only by a registered instrument. All other "
            "leases may be made either by a registered instrument or by oral agreement accompanied by delivery of possession."
        ),
        "jurisdiction": "Central",
        "domains": ["rental"],
        "keywords": ["registered instrument", "exceeding one year", "11 months", "unregistered lease"],
    },
    {
        "id": "topa_1882_s108",
        "act": "Transfer of Property Act, 1882",
        "year": 1882,
        "section": "108",
        "title": "Rights and liabilities of lessor and lessee",
        "text": (
            "The lessor must disclose material latent defects, put the lessee in possession, and "
            "allow quiet enjoyment during the lease term. The lessee must pay rent, keep the property "
            "in good condition subject to reasonable wear and tear and irresistible force, and restore "
            "possession at termination without making unauthorized structural alterations."
        ),
        "jurisdiction": "Central",
        "domains": ["rental"],
        "keywords": ["quiet enjoyment", "wear and tear", "repairs", "structural", "latent defects"],
    },
    # --- Registration Act, 1908 ---
    {
        "id": "reg_1908_s17",
        "act": "Registration Act, 1908",
        "year": 1908,
        "section": "17",
        "title": "Documents of which registration is compulsory",
        "text": (
            "Leases of immovable property from year to year, or for any term exceeding one year, "
            "or reserving a yearly rent, as well as non-testamentary instruments creating or "
            "transferring rights in immovable property valued at Rs. 100 or upwards, must be compulsorily registered."
        ),
        "jurisdiction": "Central",
        "domains": ["rental", "general"],
        "keywords": ["compulsory registration", "12 months", "exceeding one year", "sub-registrar"],
    },
    {
        "id": "reg_1908_s49",
        "act": "Registration Act, 1908",
        "year": 1908,
        "section": "49",
        "title": "Effect of non-registration of documents required to be registered",
        "text": (
            "No document required by Section 17 or by any provision of the Transfer of Property Act "
            "to be registered shall affect any immovable property comprised therein or be received as "
            "evidence of any transaction affecting such property unless it has been registered."
        ),
        "jurisdiction": "Central",
        "domains": ["rental", "general"],
        "keywords": ["non-registration", "admissible evidence", "unregistered lease"],
    },
    # --- Indian Stamp Act, 1899 ---
    {
        "id": "stamp_1899_s35",
        "act": "Indian Stamp Act, 1899",
        "year": 1899,
        "section": "35",
        "title": "Instruments not duly stamped inadmissible in evidence",
        "text": (
            "No instrument chargeable with duty shall be admitted in evidence for any purpose or "
            "acted upon, registered, or authenticated unless such instrument is duly stamped. "
            "Actual stamp duty quantum is governed by the applicable State Stamp Act schedule."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["stamp duty", "unstamped", "inadmissible", "impounded"],
    },
    # --- Model Tenancy Act, 2021 (Central-Model) ---
    {
        "id": "mta_2021_s4",
        "act": "Model Tenancy Act, 2021",
        "year": 2021,
        "section": "4",
        "title": "Tenancy agreement to be in writing and reported to Rent Authority",
        "text": (
            "Under the Model Tenancy Act blueprint (applicable where adopted by the State), "
            "no person shall let or take on rent any premises except by an agreement in writing, "
            "and the landlord and tenant must jointly inform the Rent Authority within two months."
        ),
        "jurisdiction": "Central-Model",
        "domains": ["rental"],
        "keywords": ["written agreement", "rent authority", "registration", "model tenancy"],
    },
    {
        "id": "mta_2021_s11",
        "act": "Model Tenancy Act, 2021",
        "year": 2021,
        "section": "11",
        "title": "Security deposit cap",
        "text": (
            "Under the Model Tenancy Act blueprint (binding only in states that adopted/aligned with it), "
            "the security deposit payable by a tenant shall not exceed two months' rent in the case of "
            "residential premises, and six months' rent in the case of non-residential premises."
        ),
        "jurisdiction": "Central-Model",
        "domains": ["rental"],
        "keywords": ["security deposit", "two months", "six months", "excessive deposit", "residential"],
    },
    {
        "id": "mta_2021_s17",
        "act": "Model Tenancy Act, 2021",
        "year": 2021,
        "section": "17",
        "title": "Entry into premises by landlord or property manager",
        "text": (
            "Under the Model Tenancy Act blueprint, the landlord or property manager may enter the "
            "let premises only after giving at least twenty-four hours' prior notice in writing or "
            "through electronic mode, and only between 7:00 AM and 8:00 PM, except in emergencies."
        ),
        "jurisdiction": "Central-Model",
        "domains": ["rental"],
        "keywords": ["landlord entry", "inspection", "24 hours notice", "privacy", "without notice"],
    },
    {
        "id": "mta_2021_s21",
        "act": "Model Tenancy Act, 2021",
        "year": 2021,
        "section": "21",
        "title": "Eviction and recovery of possession",
        "text": (
            "Under the Model Tenancy Act blueprint, a tenant shall not be evicted during the continuance "
            "of tenancy except in accordance with an order of the Rent Court/Authority on specified grounds. "
            "Self-help eviction clauses allowing a landlord to forcefully lock out a tenant or disconnect "
            "essential utilities without due process are unlawful."
        ),
        "jurisdiction": "Central-Model",
        "domains": ["rental"],
        "keywords": ["eviction", "lockout", "disconnect utilities", "electricity", "water", "forceful entry"],
    },
    # --- Information Technology Act, 2000 ---
    {
        "id": "it_2000_s10a",
        "act": "Information Technology Act, 2000",
        "year": 2000,
        "section": "10A",
        "title": "Validity of contracts formed through electronic means",
        "text": (
            "Where in a contract formation, the communication of proposals, the acceptance of proposals, "
            "and the revocation of proposals and acceptances are expressed in electronic form or by means "
            "of an electronic record, such contract shall not be deemed unenforceable solely on the ground "
            "that such electronic form or means was used for that purpose."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["e-sign", "electronic contract", "digital signature", "email acceptance"],
    },
    # --- Arbitration and Conciliation Act, 1996 ---
    {
        "id": "arb_1996_s12_5",
        "act": "Arbitration and Conciliation Act, 1996",
        "year": 1996,
        "section": "12(5)",
        "title": "Ineligibility and unilateral appointment of arbitrators",
        "text": (
            "Any person whose relationship with the parties or counsel or subject matter falls under "
            "the Seventh Schedule is ineligible to be appointed as an arbitrator. Consistent with Indian "
            "Supreme Court precedent interpreting Section 12(5), clauses empowering one party (e.g., "
            "only the employer or landlord) to unilaterally appoint a sole arbitrator are invalid."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental", "employment"],
        "keywords": ["arbitration", "sole arbitrator", "unilateral appointment", "arbitrator"],
    },
    # --- Consumer Protection Act, 2019 ---
    {
        "id": "cpa_2019_s2_46",
        "act": "Consumer Protection Act, 2019",
        "year": 2019,
        "section": "2(46)",
        "title": "Definition of unfair contract",
        "text": (
            "An 'unfair contract' means a contract between a manufacturer or trader or service provider "
            "and a consumer having such terms which cause significant change in the rights of such consumer, "
            "including requiring manifestly excessive security deposits, imposing disproportionate penalties "
            "for breach, refusing early repayment on acceptance of penalty, entitling a party to terminate "
            "unilaterally without reasonable cause, or imposing unreasonable charges or obligations."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental"],
        "keywords": ["unfair contract", "unilateral termination", "excessive security deposit", "disproportionate penalty"],
    },
    {
        "id": "cpa_2019_s49_2",
        "act": "Consumer Protection Act, 2019",
        "year": 2019,
        "section": "49(2)",
        "title": "Power to declare unfair contract terms null and void",
        "text": (
            "The State Consumer Disputes Redressal Commission (and National Commission under Section 59(2)) "
            "has jurisdiction to entertain complaints where the value of goods or services exceeds threshold "
            "limits and may declare any terms of a contract, which are unfair to any consumer, to be null and void."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "rental"],
        "keywords": ["null and void", "unfair terms", "consumer commission"],
    },
    # --- Digital Personal Data Protection Act, 2023 ---
    {
        "id": "dpdp_2023_s5_6",
        "act": "Digital Personal Data Protection Act, 2023",
        "year": 2023,
        "section": "5-6",
        "title": "Notice and consent requirements for personal data",
        "text": (
            "Every request for consent to process personal data must be accompanied or preceded by a "
            "clear itemized notice specifying the personal data to be processed and the purpose. Consent "
            "must be free, specific, informed, unconditional, and unambiguous, with the right to withdraw "
            "consent as easily as it was given."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "employment", "rental"],
        "keywords": ["personal data", "privacy", "biometric", "aadhaar", "surveillance", "consent", "third party data"],
    },
    {
        "id": "dpdp_2023_s11_12",
        "act": "Digital Personal Data Protection Act, 2023",
        "year": 2023,
        "section": "11-12",
        "title": "Rights of Data Principal",
        "text": (
            "A Data Principal has the right to obtain a summary of personal data processed and entities "
            "with whom it is shared, and the right to correction, completion, updating, and erasure of "
            "personal data once the specified purpose is no longer served, unless retention is required by law."
        ),
        "jurisdiction": "Central",
        "domains": ["general", "employment"],
        "keywords": ["data erasure", "data retention", "data access", "personal data"],
    },
    # --- Copyright Act, 1957 ---
    {
        "id": "copyright_1957_s17c",
        "act": "Copyright Act, 1957",
        "year": 1957,
        "section": "17(c)",
        "title": "Ownership of copyright in works created during employment",
        "text": (
            "In the case of a work made in the course of the author's employment under a contract of "
            "service or apprenticeship, the employer shall, in the absence of any agreement to the contrary, "
            "be the first owner of the copyright therein. Overbroad IP clauses claiming personal open-source, "
            "weekend, or unrelated inventions created without company resources or time go beyond Section 17(c)."
        ),
        "jurisdiction": "Central",
        "domains": ["employment"],
        "keywords": ["intellectual property", "ip assignment", "copyright", "moonlighting", "weekend", "personal project"],
    },
    # --- Labour Codes ---
    {
        "id": "osh_2020_s6_1_f",
        "act": "Occupational Safety, Health and Working Conditions Code, 2020",
        "year": 2020,
        "section": "6(1)(f)",
        "title": "Compulsory issuance of formal appointment letter",
        "text": (
            "Every employer of an establishment is required to issue a formal appointment letter to "
            "every employee on appointment in the establishment, containing prescribed particulars "
            "such as designation, category, wages, and statutory entitlements."
        ),
        "jurisdiction": "Central",
        "domains": ["employment"],
        "keywords": ["appointment letter", "offer letter", "contract of employment", "written terms"],
    },
    {
        "id": "wages_2019_s18",
        "act": "Code on Wages, 2019",
        "year": 2019,
        "section": "18",
        "title": "Authorized deductions from wages",
        "text": (
            "Deductions from the wages of an employee may be made only for authorized grounds specified "
            "in the Code (such as fines after due opportunity, absence from duty, damage/loss directly "
            "attributable to neglect, statutory taxes/PF). Blanket clauses permitting the employer to "
            "withhold earned salary or forfeit unpaid wages arbitrarily on resignation are restricted."
        ),
        "jurisdiction": "Central",
        "domains": ["employment"],
        "keywords": ["salary withholding", "forfeit salary", "deduction from wages", "earned wages", "full and final"],
    },
    {
        "id": "ss_2020_s53",
        "act": "Code on Social Security, 2020",
        "year": 2020,
        "section": "53",
        "title": "Gratuity eligibility and fixed-term employee parity",
        "text": (
            "Gratuity is payable on termination after five years of continuous service, except for "
            "fixed-term employees who are entitled to gratuity on a pro-rata basis if they render "
            "service for a period of one year under a fixed-term contract, ensuring parity with permanent workers."
        ),
        "jurisdiction": "Central",
        "domains": ["employment"],
        "keywords": ["gratuity", "fixed-term", "social security", "pro-rata", "benefits"],
    },
]


def get_seed_sections() -> list[StatuteSection]:
    """Return validated StatuteSection objects for the curated core corpus."""
    return [StatuteSection(**item) for item in _SEED_DATA]


def export_seed_corpus(output_path: Path = STATUTES_JSONL) -> Path:
    """Write the curated statutory corpus to JSONL and return the path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections = get_seed_sections()
    with output_path.open("w", encoding="utf-8") as fh:
        for sec in sections:
            fh.write(sec.model_dump_json() + "\n")
    return output_path


def load_statutes(path: Path = STATUTES_JSONL) -> list[StatuteSection]:
    """Load indexed statutory sections from JSONL (auto-seeding if missing)."""
    if not path.exists():
        export_seed_corpus(path)
    sections: list[StatuteSection] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                sections.append(StatuteSection(**json.loads(line)))
    return sections
