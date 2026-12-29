package com.conduit.backendgateway.rag;

import static org.assertj.core.api.Assertions.assertThat;

import com.conduit.backendgateway.rag.DocumentScope.Titles;
import java.util.List;
import java.util.UUID;
import org.junit.jupiter.api.Test;

/** P0.5C: only an explicit reference to exactly one document narrows the search. */
class DocumentScopeTest {

    private static final UUID EARTH = UUID.randomUUID();
    private static final UUID PARSING = UUID.randomUUID();
    private static final UUID TABLES = UUID.randomUUID();
    private static final List<Titles> DOCS = List.of(
            Titles.of(EARTH, "Trái Đất.txt", "Trái Đất"),
            Titles.of(PARSING, "1601.02403.txt", "Deep Parsing"),
            Titles.of(TABLES, "deep_parsing_of_tables.pdf", null));

    private static DocumentScope.Match find(String question) {
        return DocumentScope.find(question, DOCS);
    }

    @Test
    void aMentionedTopicIsNotADocumentReference() {
        for (String q : List.of("Tàu thăm dò trở về Trái Đất có bao nhiêu mẫu vật?", "Trái Đất có bao nhiêu vệ tinh?",
                "How does deep parsing work?", "What is it?", "", "Deep Parsings: which?")) {
            assertThat(find(q)).as(q).isNull();
        }
    }

    @Test
    void quotedCuedAndLeadingTitlesAreReferences() {
        assertThat(find("Trong “Trái Đất”, chương nào nói về đại dương?").document()).isEqualTo(EARTH);
        assertThat(find("Theo tài liệu Trái Đất thì đại dương chiếm bao nhiêu?").document()).isEqualTo(EARTH);
        assertThat(find("In the paper Deep Parsing which corpus is used?").document()).isEqualTo(PARSING);
        assertThat(find("Deep Parsing What data is used?").document()).isEqualTo(PARSING);
        assertThat(find("trái đất: đại dương chiếm bao nhiêu?").document()).isEqualTo(EARTH);
    }

    @Test
    void theLongestTitleWinsAndSeveralDocumentsAreAmbiguous() {
        assertThat(find("In the file deep parsing of tables, which corpus?").document()).isEqualTo(TABLES);
        assertThat(find("Compare \"Deep Parsing\" with \"Trái Đất\"")).isNull();
        assertThat(find("Compare the file deep parsing of tables with the paper Deep Parsing")).isNull();
        assertThat(find("Compare the paper Deep Parsing with the file deep parsing of tables")).isNull();
        assertThat(find("Which profile Deep Parsing needs?")).isNull();
        UUID copy = UUID.randomUUID();
        assertThat(DocumentScope.find("\"Deep Parsing\" which corpus?",
                List.of(DOCS.get(1), Titles.of(copy, "copy.txt", "Deep Parsing")))).isNull();
    }

    @Test
    void onlyTheTitleIsRemovedAndATitleAloneIsNotAQuestion() {
        assertThat(find("Deep Parsing What (data) - exactly? ").query()).isEqualTo("What (data) - exactly? ");
        assertThat(find("In \"Deep Parsing\", what data?").query()).isEqualTo("In , what data?");
        assertThat(find("\"Deep Parsing\"")).isNull();
        assertThat(find("Deep Parsing:")).isNull();
    }

    @Test
    void codesAndCutTitlesAreNotNames() {
        assertThat(Titles.of(EARTH, "1601.02403.txt", null).names()).allMatch(n -> n.endsWith(".txt"));
        assertThat(Titles.of(EARTH, null, "A very long title…").names()).isEmpty();
        assertThat(Titles.of(EARTH, null, "faq").names()).isEmpty();
    }
}
