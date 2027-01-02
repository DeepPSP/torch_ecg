.. _howto:

How-to Guides
=============

A recipe for one task each: what the goal is, the smallest code that
reaches it, the test to write, and the place where the rest of the
package picks the new piece up.  The tasks are the three points at
which the package is extended: the loss, the augmenters, and the
readers of databases.

.. toctree::
   :maxdepth: 1

   custom_loss
   add_augmenter
   add_database_reader

The code of a page, read from top to bottom, forms one script; each
block assumes the ones before it.  What follows a ``#`` at the end of
a line is what that line evaluates to.
