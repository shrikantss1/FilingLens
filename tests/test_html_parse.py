from filinglens.html_parse import chunk_filing, fiscal_focus, heading_level, item_of, looks_like_heading, parse_filing_html, promote_headings


def page(body):
    return f"<html><body>{body}</body></html>".encode()


def bold(text):
    return f'<p><font style="font-weight:bold;">{text}</font></p>'


def test_heading_levels():
    assert heading_level("PART II") == 2
    assert heading_level("Item 1A. Risk Factors") == 3
    assert heading_level("ITEM 7. Management's Discussion") == 3
    assert heading_level("NOTE 9. Supplemental Cash Flow Information") == 4
    assert heading_level("Liquidity") == 4


def test_what_counts_as_a_heading():
    assert looks_like_heading("Item 1A. Risk Factors")
    assert not looks_like_heading("Table of Contents")
    assert not looks_like_heading("57")
    assert not looks_like_heading("(continued)")
    assert not looks_like_heading("word " * 30)


def test_bold_blocks_become_headings_but_paragraphs_do_not():
    html = page(
        bold("Item 7.") .replace("</p>", "") + '<font style="font-weight:bold;"> Management Discussion</font></p>'
        + '<p><font style="font-weight:bold;">Lead-in:</font> then ordinary text that follows it.</p>'
        + "<p>Plain paragraph.</p>"
        + "<table><tr><td><p><b>Bold inside a table</b></p></td></tr></table>")
    out = promote_headings(html).decode()
    assert "<h3>Item 7. Management Discussion</h3>" in out
    assert out.count("<h3>") == 1 and "<h2>" not in out and "<h4>" not in out   # lead-in, plain text, table: untouched
    assert "<p>Plain paragraph.</p>" in out


def test_consecutive_bold_lines_become_one_heading():
    html = page(bold("3M Company and Subsidiaries") + bold("Consolidated Statement of Cash Flows")
                + bold("Years ended December 31") + "<p>Body text.</p>" + bold("Liquidity") + "<p>More text.</p>")
    out = promote_headings(html).decode()
    assert ("<h4>3M Company and Subsidiaries Consolidated Statement of Cash Flows "
            "Years ended December 31</h4>") in out
    assert "<h4>Liquidity</h4>" in out            # separated by body text: stays its own heading
    assert out.count("<h4>") == 2


def test_item_and_part_lines_are_headings_even_without_bold():
    html = page("<div>Part I</div><div>Item 1A. Risk Factors.</div>"
                "<p>Item 1A of this report discusses the risk factors that may affect the company in detail.</p>"
                "<p>Net sales rose in the year.</p>")
    out = promote_headings(html).decode()
    assert "<h2>Part I</h2>" in out and "<h3>Item 1A. Risk Factors.</h3>" in out
    assert out.count("<h2>") + out.count("<h3>") + out.count("<h4>") == 2   # the long sentence and plain paragraph stay text


def test_running_page_headers_are_removed():
    html = page("<div>PART II</div><div>Item 8. Financial Statements</div><p>Page one text.</p>"
                "<div>PART II</div><div>Item 8</div><p>Page two text.</p>"
                "<div>Item 9. Changes in Accountants</div><p>Other.</p><div>Item 8</div>")
    out = promote_headings(html).decode()
    assert out.count("Part II") + out.count("PART II") == 1       # the repeat on page two is gone
    assert out.count("Item 8") == 2                                # the heading, and a later real return to Item 8
    assert "<h3>Item 9. Changes in Accountants</h3>" in out


def test_item_of():
    assert item_of(["PART II", "Item 7A. Quantitative and Qualitative", "Interest rates"]) == "Item 7A"
    assert item_of(["Liquidity"]) is None
    assert item_of([]) is None and item_of(None) is None


def test_parse_gives_sections_and_clean_tables():
    html = page(
        bold("PART II") + bold("Item 8. Financial Statements") + bold("Consolidated Statement of Cash Flows")
        + "<p>Some text.</p>"
        "<table>"
        "<tr><td></td><td></td><td>2018</td><td></td><td>2017</td><td></td></tr>"
        "<tr><td>Capital spending</td><td>$</td><td>(1,577</td><td>)</td><td>(1,373</td><td>)</td></tr>"
        "<tr><td>Growth</td><td></td><td>5.1</td><td>%</td><td>4.0</td><td>%</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "</table>")
    doc = parse_filing_html(html)
    headings = [t.text for t in doc.texts if t.label.value == "section_header"]
    assert headings == ["PART II", "Item 8. Financial Statements", "Consolidated Statement of Cash Flows"]
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (3, 3)
    markdown = table.export_to_markdown(doc)
    assert "(1,577)" in markdown and "5.1%" in markdown and "$" not in markdown


def test_chunks_carry_their_item_and_no_pages():
    from filinglens.chunking import make_chunker

    html = page(bold("PART II") + bold("Item 8. Financial Statements") + bold("Note 1. Basis")
                + "<p>The company prepares its statements under GAAP.</p>")
    rows = list(chunk_filing(parse_filing_html(html), make_chunker("markdown", 1024)))
    assert rows and rows[0]["item"] == "Item 8" and rows[0]["pages"] == []
    assert rows[0]["headings"][-1] == "Note 1. Basis"


def test_fiscal_focus_is_read_from_the_cover_tags():
    raw = (b'<html><ix:nonNumeric name="dei:DocumentFiscalYearFocus" contextRef="c">2027</ix:nonNumeric>'
           b'<ix:nonNumeric name="dei:DocumentFiscalPeriodFocus" contextRef="c"><span>Q3</span></ix:nonNumeric></html>')
    assert fiscal_focus(raw) == (2027, "Q3")
    assert fiscal_focus(b"<html>no tags</html>") == (None, None)
