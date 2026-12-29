import re, xml.etree.ElementTree as ET
def parse(xml_bytes):
    txt = xml_bytes.decode('utf-8', 'ignore'); start = txt.find('<xbrli:xbrl')
    facts = {}
    for el in ET.fromstring(txt[start:]):
        ctx = el.get('contextRef')
        if ctx and el.text is not None:
            c = re.sub(r'(_Context)?I$', '', ctx)          # 'ShareholdingPattern_ContextI' and 'ShareholdingPatternI' -> 'ShareholdingPattern'
            facts[(el.tag.split('}')[-1], c)] = el.text.strip()
    def num(tag, *ctxs):
        for c in ctxs:
            v = facts.get((tag, c))
            if v not in (None, ''):
                try: return float(v)
                except ValueError: pass
        return None
    total = num('NumberOfShares', 'ShareholdingPattern')
    # shares held by the depositary: 'CustodianOrDRHolder' (newer taxonomy) or 'OverseasDepositories' (older), any context suffix
    dr_vals = []
    for (tag, c), v in facts.items():
        if tag == 'NumberOfShares' and (c.startswith('CustodianOrDRHolder') or c.startswith('OverseasDepositories')):
            try: dr_vals.append(float(v))
            except ValueError: pass
    dr = max(dr_vals) if dr_vals else None
    def first_pos(*ctxs):
        for c in ctxs:
            v = num('NumberOfShares', c)
            if v: return v
        return 0.0
    # foreign institutions in total (FPI categories plus other foreign institutions); taxonomies label it differently
    fpi = first_pos('InstitutionsForeign', 'InstitutionsForeignPortfolioInvestor', 'ForeignPortfolioInvestor')
    if not fpi:
        fpi = sum(num('NumberOfShares', c) or 0 for c in ('InstitutionsForeignPortfolioInvestorCategoryOne', 'InstitutionsForeignPortfolioInvestorCategoryTwo',
                                                           'InstitutionsForeignPortfolioInvestorCatergoryOne', 'InstitutionsForeignPortfolioInvestorCatergoryTwo'))
    fii = num('NumberOfShares', 'ForeignInstitutions') or 0          # legacy FII category, zero in our files
    nri = first_pos('NonResidentIndians', 'NonResidentIndividualsOrForeignIndividuals')
    other = sum(num('NumberOfShares', c) or 0 for c in ('ForeignNationals', 'ForeignCompanies', 'ForeignDirectInvestment'))
    lim = num('PercentageOfBoardApprovedLimits', 'Main', 'One'); used = num('PercentageOfLimitsUtilized', 'Main', 'One')
    out = dict(report_date=facts.get(('DateOfReport', 'Main')) or facts.get(('DateOfReport', 'One')), total_shares=total, lim_raw=lim, used_raw=used)
    if total:
        out.update(fpi_pct=100*(fpi or 0)/total, fii_pct=100*fii/total, dr_pct=100*(dr or 0)/total, nri_pct=100*(nri or 0)/total, other_foreign_pct=100*other/total)
        out['foreign_total_pct'] = out['fpi_pct'] + out['fii_pct'] + out['dr_pct'] + out['nri_pct'] + out['other_foreign_pct']
    return out
