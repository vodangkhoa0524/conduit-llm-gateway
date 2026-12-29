package com.conduit.backendgateway.rag;

import com.conduit.backendgateway.repository.KnowledgeBaseRepository.IndexedChunk;
import com.conduit.backendgateway.repository.KnowledgeBaseRepository.RetrievedChunk;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Optional operations on V17 headings. No second embedding, no recursive traversal. */
public record StructuredRetrieval(boolean lookup, boolean expand, boolean location) {
    public static final StructuredRetrieval OFF = new StructuredRetrieval(false, false, false);
    private static final int MAX_EXPLICIT = 3;
    private static final int MAX_REFERENCES = 2;
    private static final int SEEDS = 3;

    // Only these tokens can enter the bound PostgreSQL regex. Avoid parsing "Điều 3.2" as "Điều 3".
    private static final Pattern IDENTIFIER = Pattern.compile(
            "(?iuU)\\b(điều|chương|mục|article|chapter|section)\\s+"
                    + "([0-9]{1,6}(?:\\.[0-9]{1,6}){0,4}[a-z]?|[ivxlcdm]{1,10})\\b(?!\\.[0-9])");
    private static final Pattern EXTERNAL = Pattern.compile(
            "(?iuU)^\\s+(?:(?:của|tại)\\s+)?(?:luật|bộ luật|nghị định|thông tư|of\\s+)\\b"
                    + "(?!\\s+này\\b)");

    public static StructuredRetrieval from(Map<String, Object> params) {
        return new StructuredRetrieval(Boolean.TRUE.equals(params.get("metadata_lookup")),
                Boolean.TRUE.equals(params.get("expand_references")),
                Boolean.TRUE.equals(params.get("include_location")));
    }

    @FunctionalInterface
    public interface Lookup {
        List<IndexedChunk> search(UUID document, String headingPattern, int limit);
    }

    private record Id(String label, String number) {
        String pattern() {
            // PostgreSQL ~* in the C locale only folds ASCII. Spell out non-ASCII case pairs.
            String prefix = switch (label) {
                case "điều" -> "[đĐ]i[ềỀ]u";
                case "chương" -> "ch[ưƯ][ơƠ]ng";
                case "mục" -> "m[ụỤ]c";
                default -> label;
            } + "[[:space:]]+";
            // Structure chunking also produces headings like "3.2 Methods".
            if (label.equals("section") && Character.isDigit(number.charAt(0))) {
                prefix = "(" + prefix + ")?";
            }
            return "^" + prefix + number.replace(".", "[.]") + "($|[[:space:]:–—-]|[.]([^0-9]|$))";
        }
    }

    private static Set<Id> identifiers(String text, boolean internalOnly) {
        Set<Id> ids = new LinkedHashSet<>();
        String normalized = Normalizer.normalize(text, Normalizer.Form.NFC);
        Matcher m = IDENTIFIER.matcher(normalized);
        while (m.find() && ids.size() < MAX_EXPLICIT + 1) {
            if (internalOnly && EXTERNAL.matcher(normalized).region(m.end(), normalized.length()).lookingAt()) {
                continue;
            }
            String label = m.group(1).toLowerCase(Locale.ROOT);
            String number = m.group(2);
            if (!Character.isDigit(number.charAt(0)) && !isRoman(label, number)) {
                continue;
            }
            ids.add(new Id(label, number.toLowerCase(Locale.ROOT)));
        }
        return ids;
    }

    /** "các mục vi phạm" is not Mục VI: lowercase numerals count only after chương/chapter. */
    private static boolean isRoman(String label, String number) {
        return number.equals(number.toUpperCase(Locale.ROOT))
                || (label.equals("chương") || label.equals("chapter")) && number.matches("[ivx]+");
    }

    private record Key(UUID document, int index) {}
    private record Target(UUID document, Id id) {}

    private static Key key(IndexedChunk c) {
        return new Key(c.getKnowledgeBaseId(), c.getChunkIndex());
    }

    public List<RetrievedChunk> rank(String question, List<RetrievedChunk> base, int limit, Lookup search) {
        if ((!lookup && !expand) || base.stream().anyMatch(c ->
                !(c instanceof IndexedChunk indexed) || indexed.getKnowledgeBaseId() == null)) {
            return base;
        }
        Map<Key, IndexedChunk> ranked = new LinkedHashMap<>();
        Set<Id> explicit = lookup && question != null ? identifiers(question, false) : Set.of();
        if (lookup && explicit.size() <= MAX_EXPLICIT) {
            for (Id id : explicit) {
                for (IndexedChunk c : search.search(null, id.pattern(), explicit.size() == 1 ? 2 : 1)) {
                    ranked.putIfAbsent(key(c), c);
                }
            }
        }
        // Keep primary results ahead of references. The original retrieved text and cosine
        // are preserved even when an explicit lookup moves a result to the front.
        for (RetrievedChunk c : base) {
            if (c instanceof IndexedChunk indexed) {
                ranked.putIfAbsent(key(indexed), indexed);
            }
        }
        List<RetrievedChunk> result = new ArrayList<>(ranked.values());
        if (expand && limit > 1) {
            List<IndexedChunk> seeds = ranked.values().stream().limit(Math.min(SEEDS, limit - 1)).toList();
            Set<Target> visited = new HashSet<>();
            int insert = seeds.size();
            for (IndexedChunk seed : seeds) {
                UUID doc = seed.getKnowledgeBaseId();
                if (doc == null || seed.getChunkText() == null) {
                    continue;
                }
                String prefix = seed.getContextPrefix();
                Set<Id> self = prefix == null ? Set.of() : identifiers(prefix, false);
                for (Id ref : identifiers(seed.getChunkText(), true)) {
                    if (visited.size() >= MAX_REFERENCES || insert >= limit) {
                        break;
                    }
                    if (self.contains(ref) || !visited.add(new Target(doc, ref))) {
                        continue;
                    }
                    for (IndexedChunk c : search.search(doc, ref.pattern(), 1)) {
                        if (!doc.equals(c.getKnowledgeBaseId())) {
                            continue;
                        }
                        IndexedChunk previous = ranked.get(key(c));
                        if (previous != null && result.indexOf(previous) < insert) {
                            continue;
                        }
                        if (previous != null) {
                            result.remove(previous);
                        }
                        ranked.put(key(c), c);
                        result.add(insert++, c);
                    }
                }
            }
        }
        return result.stream().limit(limit).toList();
    }
}
