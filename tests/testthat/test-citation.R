test_that("citation year is 2021", {
  cit_path <- system.file("CITATION", package = "cpi")
  if (!nzchar(cit_path)) {
    cit_path <- testthat::test_path("..", "..", "inst", "CITATION")
  }
  cit <- utils::readCitationFile(cit_path)
  expect_equal(cit$year, "2021")
})
