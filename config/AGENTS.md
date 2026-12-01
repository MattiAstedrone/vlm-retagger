# AGENTS.md — config/

Inherits the root `AGENTS.md`. Read it first.

## Files

- `vocabulary.txt`: our label vocabulary. Its header gives the format (`Name = synonyms > Parents`, `- = dropped`).
- `photoprism-rules.yml`: PhotoPrism's default vocabulary, `internal/ai/classify/rules.yml` (AGPL-3.0), fetched by
  `python -m classifier.fetch_rules` and checked by SHA-256; git-ignored, not part of the repo (D38). Never edit it;
  `vocabulary.txt` wins where the two differ, and its terms for Portrait, Landscape or a dropped name pass through as
  their own labels.
- `junk-captions.txt`: file captions that count as empty (D18), one exact string per line, case-insensitive.

## Contracts

- **A parent only where the child always implies it.** A tree, snow or water doesn't make a nature photo, a bare wing
  may be a gull's, a field may be a lawn. Check a new parent against the stored answers before adding it.
- **Portrait and Landscape are never written** (D26): their synonyms map to People or are dropped.
- **Reuse PhotoPrism's broad names** (People, Aircraft, Bird, Animal, Vehicle, Building) as parents.
- **PhotoPrism's renames count only where always true** (D41): a word that is a kind of its label keeps its name with
  the label as parent (`Laptop > Computer`); one the label only often goes with, or takes in another sense, stands
  alone (`Pot`, `Kite`). Each goes in the vocabulary's last section, in alphabetical order.
- **Every edit changes `rules.version()`** (root AGENTS.md section 3). Replay the stored answers with
  `pipeline plan --reapply` and compare the plans.
