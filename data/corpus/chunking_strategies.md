# Structure-Aware Chunking Strategies

## Problems with Naive Fixed-Size Splitting
Splitting plain text strictly every N characters often cuts tables, code blocks, and definitions in half. Once a paragraph loses its parent heading, the retriever can no longer tell which API endpoint, policy, or subsystem the passage describes.

## Heading-Aware Windows with Overlap
Structure-aware chunking parses Markdown heading hierarchies (H1 through H4) first so each segment preserves a breadcrumb such as "API > Authentication". Long sections are then sliced into overlapping word windows—commonly 120 to 300 words with 15 to 20 percent overlap—to retain boundary context across consecutive chunks.

## Token Budgets and Metadata
Prepending the document title and section breadcrumb directly to chunk text improves both BM25 exact matching and dense embedding alignment. Tracking token estimates per chunk helps prevent context-window overflow during synthesis.
