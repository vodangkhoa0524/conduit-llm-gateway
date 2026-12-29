package com.conduit.backendgateway.rag;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * P0.5C: finds the one document a question explicitly REFERS to, so retrieval can stay inside it and embed the question
 * without the title. Same rule as {@code referenced_document} in experiments/rag/retrieval_experiments.py.
 *
 * <p>A title that is merely mentioned does not count: "Trái Đất có bao nhiêu..." is about the Earth, not a request to
 * read the file named "Trái Đất". On MLQA dev, scoping on any mentioned title picked the wrong document for 6 of 33
 * questions. A reference is a quoted title, a title after a cue such as "tài liệu" or "paper", or a title that opens the
 * question and is followed by a break or a capitalised question. Anything ambiguous returns null: search everything.
 */
public final class DocumentScope {

    /** Titles that may name a document: the file name and, when known, the title inside the text. */
    public record Titles(UUID document, Set<String> names) {
        public static Titles of(UUID document, String fileName, String heading) {
            Set<String> names = new LinkedHashSet<>();
            addName(names, heading);
            if (fileName != null) {
                addName(names, fileName.replaceFirst("\\.[A-Za-z0-9]{1,5}$", "").replace('_', ' '));
                addName(names, fileName);
            }
            return new Titles(document, names);
        }

        private static void addName(Set<String> names, String value) {
            if (value == null) {
                return;
            }
            String name = Normalizer.normalize(value, Normalizer.Form.NFC).replaceAll("\\s+", " ").strip();
            // A cut-off title ("...") never matches; codes such as "1601.02403" are not titles.
            if (name.length() >= MIN_TITLE_CHARS && !name.endsWith("…") && name.chars().anyMatch(Character::isLetter)) {
                names.add(name);
            }
        }
    }

    /** {@code query} is the question with the title removed; every other character is kept. */
    public record Match(UUID document, String title, String query) {
    }

    static final int MIN_TITLE_CHARS = 8;
    private static final int FLAGS = Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE | Pattern.UNICODE_CHARACTER_CLASS;
    private static final Pattern CUE = Pattern.compile(
            "(?<!\\w)(?:tài liệu|văn bản|tệp|bài viết|bài báo|file|document|paper|article|titled|entitled)"
                    + "(?:\\s+(?:có tên|tên|named|called|titled))?\\s*[:,]?\\s*$", FLAGS);
    private static final Pattern BREAK = Pattern.compile("^\\s*[:?.!;–-]");
    private static final Map<Character, Character> QUOTES = Map.of('"', '"', '“', '”', '«', '»', '\'', '\'', '‘', '’');

    private DocumentScope() {
    }

    private record Hit(UUID document, String title, int start, int end) {
    }

    public static Match find(String question, List<Titles> documents) {
        if (question == null || question.isBlank()) {
            return null;
        }
        String text = Normalizer.normalize(question, Normalizer.Form.NFC);
        List<Hit> hits = new ArrayList<>();
        for (Titles d : documents) {
            for (String name : d.names()) {
                Matcher m = Pattern.compile("(?<!\\w)" + Pattern.quote(name) + "(?!\\w)", FLAGS).matcher(text);
                while (m.find()) {
                    hits.add(new Hit(d.document(), name, m.start(), m.end()));
                }
            }
        }
        // A title found only inside a longer title is part of that title. Found elsewhere as well, it names a second
        // document, and the question is ambiguous.
        List<Hit> longest = hits.stream().filter(h -> hits.stream().noneMatch(o -> o.start() <= h.start()
                && h.end() <= o.end() && o.end() - o.start() > h.end() - h.start()))
                .sorted(Comparator.comparingInt(Hit::start)).toList();
        if (longest.isEmpty() || longest.stream().map(Hit::document).distinct().count() != 1) {
            return null;
        }
        Hit hit = longest.get(0);
        String before = text.substring(0, hit.start());
        String after = text.substring(hit.end());
        boolean quoted = !before.isEmpty() && !after.isEmpty()
                && Character.valueOf(after.charAt(0)).equals(QUOTES.get(before.charAt(before.length() - 1)));
        if (!quoted && !opensTheQuestion(before, after) && !CUE.matcher(before).find()) {
            return null;
        }
        String rest;
        if (quoted) {
            rest = before.substring(0, before.length() - 1) + after.substring(1);
        } else {
            boolean joined = !after.isEmpty() && Character.isWhitespace(after.charAt(0))
                    && (before.isEmpty() || Character.isWhitespace(before.charAt(before.length() - 1)));
            rest = before + (joined ? after.substring(1) : after);
        }
        return rest.chars().anyMatch(Character::isLetterOrDigit) ? new Match(hit.document(), hit.title(), rest) : null;
    }

    private static boolean opensTheQuestion(String before, String after) {
        if (!before.isBlank() || after.isBlank()) {
            return false;
        }
        return BREAK.matcher(after).find()
                || Character.isWhitespace(after.charAt(0)) && Character.isUpperCase(after.strip().codePointAt(0));
    }
}
