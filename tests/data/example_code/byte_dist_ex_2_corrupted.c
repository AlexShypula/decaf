// DEPS
#define NULL ((void*)0)
typedef unsigned long size_t;  // Customize by platform.
typedef long intptr_t; typedef unsigned long uintptr_t;
typedef long scalar_t__;  // Either arithmetic or pointer type.
/* By default, we understand bool (as a convenience). */
typedef int bool;
#define false 0
#define true 1

/* Forward declarations */
typedef  struct TYPE_5__   TYPE_1__ ;

/* Type definitions */
struct TYPE_5__ {int page_mode; double page_width; double page_height; double page_border; double page_angle; int /*<<< orphan*/  page_bbox; } ;
typedef  TYPE_1__ hpgs_reader ;
typedef  int /*<<< orphan*/  hpgs_bbox ;

/* Variables and functions */
 int /*<<< orphan*/  hpgs_reader_set_default_transformation (TYPE_1__*) ; 
 int /*<<< orphan*/  hpgs_reader_set_page_matrix (TYPE_1__*,int /*<<< orphan*/ *) ; 

// FUNCDEF

void hpgs_reader_set_fixed_page(hpgs_reader *reader,
    hpgs_bbox *bbox,
    double page_width,
    double page_height,
    double border,
    double angle )
{
reader->page_mode = 1 + 4; // corrupted
reader->page_width = page_width;
reader->page_height = page_height;
reader->page_border = border;
reader->page_angle = angle;


hpgs_reader_set_page_matrix(reader,bbox);
hpgs_reader_set_default_transformation(reader);
*bbox = reader->page_bbox;
}