The document is about the railway industry: a journal article, conference paper, standard,
industry report or accident investigation report. The field list says what each field means; follow these conventions as well.

- **authors:** named individuals as printed in the byline, in byline order, given names
  first. Use null for a document issued only by an organisation, such as an accident
  investigation report; put the issuing body in `organisation`.
- **organisation:** the top-level institution, such as the university, company or agency,
  not its centre or department: "University of Leeds", not "Institute for High Speed Rail
  and Systems Integration, University of Leeds". For an article, use the first author's
  affiliation; for a report or standard, the issuing body.
- **publication_year:** the year this version was published. Ignore the received, revised
  and accepted dates, and the date of the event a report investigates.
- **countries:** the countries whose railways the document studies or investigates. A site
  used only to validate a generic method does not count, nor do the authors' affiliations
  or the location of a simulator. Use null when the study is not about a particular
  country's railway.
- **subsystems:** every area the document actually studies or investigates, not areas it
  mentions in passing.
- **standards_referenced:** up to 10 standards, most frequently cited first. Count the
  citations across the whole document; `search_document` helps. Laws and regulations, such
  as ROGS, are not standards. Write each identifier as the document does, normalised to its
  usual form (for example "GM/RT2100").
- **license:** only a licence the document names. A reuse statement such as "You may reuse
  this document free of charge" that names no licence is not enough: use null.
