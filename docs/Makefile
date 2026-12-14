SPHINXBUILD ?= sphinx-build
ROOTDIR := $(abspath ..)
SOURCEDIR = $(ROOTDIR)/docs
BUILDDIR ?= $(SOURCEDIR)/_build
CACHEDIR ?= $(BUILDDIR)/cache

.PHONY: html clean

html:
	NUMBA_CACHE_DIR="$(CACHEDIR)/numba" \
	MPLCONFIGDIR="$(CACHEDIR)/matplotlib" \
	XDG_CACHE_HOME="$(CACHEDIR)/xdg" \
	PYTHONPATH="$(ROOTDIR)/src" \
	$(SPHINXBUILD) -W --keep-going -b html "$(SOURCEDIR)" "$(BUILDDIR)/html"

clean:
	@echo "Build directory: $(BUILDDIR)"
