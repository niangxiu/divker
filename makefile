PYTHON ?= python

.PHONY: all one lorenz two
all: one lorenz two

one:
	$(PYTHON) 1d.py

lorenz:
	$(PYTHON) lorenz.py

two:
	$(PYTHON) 2dad.py
