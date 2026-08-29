#ifndef NUMA_CONFIG_H
#define NUMA_CONFIG_H

enum {
    NUM_SOCKET = 8, 
    NUM_PHYSICAL_CPU_PER_SOCKET = 48, 
    SMT_LEVEL = 2,
};

const int OS_CPU_ID[NUM_SOCKET][NUM_PHYSICAL_CPU_PER_SOCKET][SMT_LEVEL] = {
    { /* socket id: 0 (corresponds to NUMA node 0) */
        { /* physical cpu id: 0 */
          0, 384,     },
        { /* physical cpu id: 1 */
          1, 385,     },
        { /* physical cpu id: 2 */
          2, 386,     },
        { /* physical cpu id: 3 */
          3, 387,     },
        { /* physical cpu id: 4 */
          4, 388,     },
        { /* physical cpu id: 5 */
          5, 389,     },
        { /* physical cpu id: 6 */
          6, 390,     },
        { /* physical cpu id: 7 */
          7, 391,     },
        { /* physical cpu id: 8 */
          8, 392,     },
        { /* physical cpu id: 9 */
          9, 393,     },
        { /* physical cpu id: 10 */
          10, 394,     },
        { /* physical cpu id: 11 */
          11, 395,     },
        { /* physical cpu id: 12 */
          12, 396,     },
        { /* physical cpu id: 13 */
          13, 397,     },
        { /* physical cpu id: 14 */
          14, 398,     },
        { /* physical cpu id: 15 */
          15, 399,     },
        { /* physical cpu id: 16 */
          16, 400,     },
        { /* physical cpu id: 17 */
          17, 401,     },
        { /* physical cpu id: 18 */
          18, 402,     },
        { /* physical cpu id: 19 */
          19, 403,     },
        { /* physical cpu id: 20 */
          20, 404,     },
        { /* physical cpu id: 21 */
          21, 405,     },
        { /* physical cpu id: 22 */
          22, 406,     },
        { /* physical cpu id: 23 */
          23, 407,     },
        { /* physical cpu id: 24 */
          24, 408,     },
        { /* physical cpu id: 25 */
          25, 409,     },
        { /* physical cpu id: 26 */
          26, 410,     },
        { /* physical cpu id: 27 */
          27, 411,     },
        { /* physical cpu id: 28 */
          28, 412,     },
        { /* physical cpu id: 29 */
          29, 413,     },
        { /* physical cpu id: 30 */
          30, 414,     },
        { /* physical cpu id: 31 */
          31, 415,     },
        { /* physical cpu id: 32 */
          32, 416,     },
        { /* physical cpu id: 33 */
          33, 417,     },
        { /* physical cpu id: 34 */
          34, 418,     },
        { /* physical cpu id: 35 */
          35, 419,     },
        { /* physical cpu id: 36 */
          36, 420,     },
        { /* physical cpu id: 37 */
          37, 421,     },
        { /* physical cpu id: 38 */
          38, 422,     },
        { /* physical cpu id: 39 */
          39, 423,     },
        { /* physical cpu id: 40 */
          40, 424,     },
        { /* physical cpu id: 41 */
          41, 425,     },
        { /* physical cpu id: 42 */
          42, 426,     },
        { /* physical cpu id: 43 */
          43, 427,     },
        { /* physical cpu id: 44 */
          44, 428,     },
        { /* physical cpu id: 45 */
          45, 429,     },
        { /* physical cpu id: 46 */
          46, 430,     },
        { /* physical cpu id: 47 */
          47, 431,     },
    },
    { 
        { /* physical cpu id: 48 */
          48, 432,     },
        { /* physical cpu id: 49 */
          49, 433,     },
        { /* physical cpu id: 50 */
          50, 434,     },
        { /* physical cpu id: 51 */
          51, 435,     },
        { /* physical cpu id: 52 */
          52, 436,     },
        { /* physical cpu id: 53 */
          53, 437,     },
        { /* physical cpu id: 54 */
          54, 438,     },
        { /* physical cpu id: 55 */
          55, 439,     },
        { /* physical cpu id: 56 */
          56, 440,     },
        { /* physical cpu id: 57 */
          57, 441,     },
        { /* physical cpu id: 58 */
          58, 442,     },
        { /* physical cpu id: 59 */
          59, 443,     },
        { /* physical cpu id: 60 */
          60, 444,     },
        { /* physical cpu id: 61 */
          61, 445,     },
        { /* physical cpu id: 62 */
          62, 446,     },
        { /* physical cpu id: 63 */
          63, 447,     },
        { /* physical cpu id: 64 */
          64, 448,     },
        { /* physical cpu id: 65 */
          65, 449,     },
        { /* physical cpu id: 66 */
          66, 450,     },
        { /* physical cpu id: 67 */
          67, 451,     },
        { /* physical cpu id: 68 */
          68, 452,     },
        { /* physical cpu id: 69 */
          69, 453,     },
        { /* physical cpu id: 70 */
          70, 454,     },
        { /* physical cpu id: 71 */
          71, 455,     },
        { /* physical cpu id: 72 */
          72, 456,     },
        { /* physical cpu id: 73 */
          73, 457,     },
        { /* physical cpu id: 74 */
          74, 458,     },
        { /* physical cpu id: 75 */
          75, 459,     },
        { /* physical cpu id: 76 */
          76, 460,     },
        { /* physical cpu id: 77 */
          77, 461,     },
        { /* physical cpu id: 78 */
          78, 462,     },
        { /* physical cpu id: 79 */
          79, 463,     },
        { /* physical cpu id: 80 */
          80, 464,     },
        { /* physical cpu id: 81 */
          81, 465,     },
        { /* physical cpu id: 82 */
          82, 466,     },
        { /* physical cpu id: 83 */
          83, 467,     },
        { /* physical cpu id: 84 */
          84, 468,     },
        { /* physical cpu id: 85 */
          85, 469,     },
        { /* physical cpu id: 86 */
          86, 470,     },
        { /* physical cpu id: 87 */
          87, 471,     },
        { /* physical cpu id: 88 */
          88, 472,     },
        { /* physical cpu id: 89 */
          89, 473,     },
        { /* physical cpu id: 90 */
          90, 474,     },
        { /* physical cpu id: 91 */
          91, 475,     },
        { /* physical cpu id: 92 */
          92, 476,     },
        { /* physical cpu id: 93 */
          93, 477,     },
        { /* physical cpu id: 94 */
          94, 478,     },
        { /* physical cpu id: 95 */
          95, 479,     },
    },
    { /* socket id: 1 (corresponds to NUMA node 1) */
        { /* physical cpu id: 0 */
          96, 480,     },
        { /* physical cpu id: 1 */
          97, 481,     },
        { /* physical cpu id: 2 */
          98, 482,     },
        { /* physical cpu id: 3 */
          99, 483,     },
        { /* physical cpu id: 4 */
          100, 484,     },
        { /* physical cpu id: 5 */
          101, 485,     },
        { /* physical cpu id: 6 */
          102, 486,     },
        { /* physical cpu id: 7 */
          103, 487,     },
        { /* physical cpu id: 8 */
          104, 488,     },
        { /* physical cpu id: 9 */
          105, 489,     },
        { /* physical cpu id: 10 */
          106, 490,     },
        { /* physical cpu id: 11 */
          107, 491,     },
        { /* physical cpu id: 12 */
          108, 492,     },
        { /* physical cpu id: 13 */
          109, 493,     },
        { /* physical cpu id: 14 */
          110, 494,     },
        { /* physical cpu id: 15 */
          111, 495,     },
        { /* physical cpu id: 16 */
          112, 496,     },
        { /* physical cpu id: 17 */
          113, 497,     },
        { /* physical cpu id: 18 */
          114, 498,     },
        { /* physical cpu id: 19 */
          115, 499,     },
        { /* physical cpu id: 20 */
          116, 500,     },
        { /* physical cpu id: 21 */
          117, 501,     },
        { /* physical cpu id: 22 */
          118, 502,     },
        { /* physical cpu id: 23 */
          119, 503,     },
        { /* physical cpu id: 24 */
          120, 504,     },
        { /* physical cpu id: 25 */
          121, 505,     },
        { /* physical cpu id: 26 */
          122, 506,     },
        { /* physical cpu id: 27 */
          123, 507,     },
        { /* physical cpu id: 28 */
          124, 508,     },
        { /* physical cpu id: 29 */
          125, 509,     },
        { /* physical cpu id: 30 */
          126, 510,     },
        { /* physical cpu id: 31 */
          127, 511,     },
        { /* physical cpu id: 32 */
          128, 512,     },
        { /* physical cpu id: 33 */
          129, 513,     },
        { /* physical cpu id: 34 */
          130, 514,     },
        { /* physical cpu id: 35 */
          131, 515,     },
        { /* physical cpu id: 36 */
          132, 516,     },
        { /* physical cpu id: 37 */
          133, 517,     },
        { /* physical cpu id: 38 */
          134, 518,     },
        { /* physical cpu id: 39 */
          135, 519,     },
        { /* physical cpu id: 40 */
          136, 520,     },
        { /* physical cpu id: 41 */
          137, 521,     },
        { /* physical cpu id: 42 */
          138, 522,     },
        { /* physical cpu id: 43 */
          139, 523,     },
        { /* physical cpu id: 44 */
          140, 524,     },
        { /* physical cpu id: 45 */
          141, 525,     },
        { /* physical cpu id: 46 */
          142, 526,     },
        { /* physical cpu id: 47 */
          143, 527,     },
    },
    { 
        { /* physical cpu id: 48 */
          144, 528,     },
        { /* physical cpu id: 49 */
          145, 529,     },
        { /* physical cpu id: 50 */
          146, 530,     },
        { /* physical cpu id: 51 */
          147, 531,     },
        { /* physical cpu id: 52 */
          148, 532,     },
        { /* physical cpu id: 53 */
          149, 533,     },
        { /* physical cpu id: 54 */
          150, 534,     },
        { /* physical cpu id: 55 */
          151, 535,     },
        { /* physical cpu id: 56 */
          152, 536,     },
        { /* physical cpu id: 57 */
          153, 537,     },
        { /* physical cpu id: 58 */
          154, 538,     },
        { /* physical cpu id: 59 */
          155, 539,     },
        { /* physical cpu id: 60 */
          156, 540,     },
        { /* physical cpu id: 61 */
          157, 541,     },
        { /* physical cpu id: 62 */
          158, 542,     },
        { /* physical cpu id: 63 */
          159, 543,     },
        { /* physical cpu id: 64 */
          160, 544,     },
        { /* physical cpu id: 65 */
          161, 545,     },
        { /* physical cpu id: 66 */
          162, 546,     },
        { /* physical cpu id: 67 */
          163, 547,     },
        { /* physical cpu id: 68 */
          164, 548,     },
        { /* physical cpu id: 69 */
          165, 549,     },
        { /* physical cpu id: 70 */
          166, 550,     },
        { /* physical cpu id: 71 */
          167, 551,     },
        { /* physical cpu id: 72 */
          168, 552,     },
        { /* physical cpu id: 73 */
          169, 553,     },
        { /* physical cpu id: 74 */
          170, 554,     },
        { /* physical cpu id: 75 */
          171, 555,     },
        { /* physical cpu id: 76 */
          172, 556,     },
        { /* physical cpu id: 77 */
          173, 557,     },
        { /* physical cpu id: 78 */
          174, 558,     },
        { /* physical cpu id: 79 */
          175, 559,     },
        { /* physical cpu id: 80 */
          176, 560,     },
        { /* physical cpu id: 81 */
          177, 561,     },
        { /* physical cpu id: 82 */
          178, 562,     },
        { /* physical cpu id: 83 */
          179, 563,     },
        { /* physical cpu id: 84 */
          180, 564,     },
        { /* physical cpu id: 85 */
          181, 565,     },
        { /* physical cpu id: 86 */
          182, 566,     },
        { /* physical cpu id: 87 */
          183, 567,     },
        { /* physical cpu id: 88 */
          184, 568,     },
        { /* physical cpu id: 89 */
          185, 569,     },
        { /* physical cpu id: 90 */
          186, 570,     },
        { /* physical cpu id: 91 */
          187, 571,     },
        { /* physical cpu id: 92 */
          188, 572,     },
        { /* physical cpu id: 93 */
          189, 573,     },
        { /* physical cpu id: 94 */
          190, 574,     },
        { /* physical cpu id: 95 */
          191, 575,     },
    },
    { /* socket id: 2 (corresponds to NUMA node 2) */
        { /* physical cpu id: 0 */
          192, 576,     },
        { /* physical cpu id: 1 */
          193, 577,     },
        { /* physical cpu id: 2 */
          194, 578,     },
        { /* physical cpu id: 3 */
          195, 579,     },
        { /* physical cpu id: 4 */
          196, 580,     },
        { /* physical cpu id: 5 */
          197, 581,     },
        { /* physical cpu id: 6 */
          198, 582,     },
        { /* physical cpu id: 7 */
          199, 583,     },
        { /* physical cpu id: 8 */
          200, 584,     },
        { /* physical cpu id: 9 */
          201, 585,     },
        { /* physical cpu id: 10 */
          202, 586,     },
        { /* physical cpu id: 11 */
          203, 587,     },
        { /* physical cpu id: 12 */
          204, 588,     },
        { /* physical cpu id: 13 */
          205, 589,     },
        { /* physical cpu id: 14 */
          206, 590,     },
        { /* physical cpu id: 15 */
          207, 591,     },
        { /* physical cpu id: 16 */
          208, 592,     },
        { /* physical cpu id: 17 */
          209, 593,     },
        { /* physical cpu id: 18 */
          210, 594,     },
        { /* physical cpu id: 19 */
          211, 595,     },
        { /* physical cpu id: 20 */
          212, 596,     },
        { /* physical cpu id: 21 */
          213, 597,     },
        { /* physical cpu id: 22 */
          214, 598,     },
        { /* physical cpu id: 23 */
          215, 599,     },
        { /* physical cpu id: 24 */
          216, 600,     },
        { /* physical cpu id: 25 */
          217, 601,     },
        { /* physical cpu id: 26 */
          218, 602,     },
        { /* physical cpu id: 27 */
          219, 603,     },
        { /* physical cpu id: 28 */
          220, 604,     },
        { /* physical cpu id: 29 */
          221, 605,     },
        { /* physical cpu id: 30 */
          222, 606,     },
        { /* physical cpu id: 31 */
          223, 607,     },
        { /* physical cpu id: 32 */
          224, 608,     },
        { /* physical cpu id: 33 */
          225, 609,     },
        { /* physical cpu id: 34 */
          226, 610,     },
        { /* physical cpu id: 35 */
          227, 611,     },
        { /* physical cpu id: 36 */
          228, 612,     },
        { /* physical cpu id: 37 */
          229, 613,     },
        { /* physical cpu id: 38 */
          230, 614,     },
        { /* physical cpu id: 39 */
          231, 615,     },
        { /* physical cpu id: 40 */
          232, 616,     },
        { /* physical cpu id: 41 */
          233, 617,     },
        { /* physical cpu id: 42 */
          234, 618,     },
        { /* physical cpu id: 43 */
          235, 619,     },
        { /* physical cpu id: 44 */
          236, 620,     },
        { /* physical cpu id: 45 */
          237, 621,     },
        { /* physical cpu id: 46 */
          238, 622,     },
        { /* physical cpu id: 47 */
          239, 623,     },
    },
    { 
        { /* physical cpu id: 48 */
          240, 624,     },
        { /* physical cpu id: 49 */
          241, 625,     },
        { /* physical cpu id: 50 */
          242, 626,     },
        { /* physical cpu id: 51 */
          243, 627,     },
        { /* physical cpu id: 52 */
          244, 628,     },
        { /* physical cpu id: 53 */
          245, 629,     },
        { /* physical cpu id: 54 */
          246, 630,     },
        { /* physical cpu id: 55 */
          247, 631,     },
        { /* physical cpu id: 56 */
          248, 632,     },
        { /* physical cpu id: 57 */
          249, 633,     },
        { /* physical cpu id: 58 */
          250, 634,     },
        { /* physical cpu id: 59 */
          251, 635,     },
        { /* physical cpu id: 60 */
          252, 636,     },
        { /* physical cpu id: 61 */
          253, 637,     },
        { /* physical cpu id: 62 */
          254, 638,     },
        { /* physical cpu id: 63 */
          255, 639,     },
        { /* physical cpu id: 64 */
          256, 640,     },
        { /* physical cpu id: 65 */
          257, 641,     },
        { /* physical cpu id: 66 */
          258, 642,     },
        { /* physical cpu id: 67 */
          259, 643,     },
        { /* physical cpu id: 68 */
          260, 644,     },
        { /* physical cpu id: 69 */
          261, 645,     },
        { /* physical cpu id: 70 */
          262, 646,     },
        { /* physical cpu id: 71 */
          263, 647,     },
        { /* physical cpu id: 72 */
          264, 648,     },
        { /* physical cpu id: 73 */
          265, 649,     },
        { /* physical cpu id: 74 */
          266, 650,     },
        { /* physical cpu id: 75 */
          267, 651,     },
        { /* physical cpu id: 76 */
          268, 652,     },
        { /* physical cpu id: 77 */
          269, 653,     },
        { /* physical cpu id: 78 */
          270, 654,     },
        { /* physical cpu id: 79 */
          271, 655,     },
        { /* physical cpu id: 80 */
          272, 656,     },
        { /* physical cpu id: 81 */
          273, 657,     },
        { /* physical cpu id: 82 */
          274, 658,     },
        { /* physical cpu id: 83 */
          275, 659,     },
        { /* physical cpu id: 84 */
          276, 660,     },
        { /* physical cpu id: 85 */
          277, 661,     },
        { /* physical cpu id: 86 */
          278, 662,     },
        { /* physical cpu id: 87 */
          279, 663,     },
        { /* physical cpu id: 88 */
          280, 664,     },
        { /* physical cpu id: 89 */
          281, 665,     },
        { /* physical cpu id: 90 */
          282, 666,     },
        { /* physical cpu id: 91 */
          283, 667,     },
        { /* physical cpu id: 92 */
          284, 668,     },
        { /* physical cpu id: 93 */
          285, 669,     },
        { /* physical cpu id: 94 */
          286, 670,     },
        { /* physical cpu id: 95 */
          287, 671,     },
    },
    { /* socket id: 3 (corresponds to NUMA node 3) */
        { /* physical cpu id: 0 */
          288, 672,     },
        { /* physical cpu id: 1 */
          289, 673,     },
        { /* physical cpu id: 2 */
          290, 674,     },
        { /* physical cpu id: 3 */
          291, 675,     },
        { /* physical cpu id: 4 */
          292, 676,     },
        { /* physical cpu id: 5 */
          293, 677,     },
        { /* physical cpu id: 6 */
          294, 678,     },
        { /* physical cpu id: 7 */
          295, 679,     },
        { /* physical cpu id: 8 */
          296, 680,     },
        { /* physical cpu id: 9 */
          297, 681,     },
        { /* physical cpu id: 10 */
          298, 682,     },
        { /* physical cpu id: 11 */
          299, 683,     },
        { /* physical cpu id: 12 */
          300, 684,     },
        { /* physical cpu id: 13 */
          301, 685,     },
        { /* physical cpu id: 14 */
          302, 686,     },
        { /* physical cpu id: 15 */
          303, 687,     },
        { /* physical cpu id: 16 */
          304, 688,     },
        { /* physical cpu id: 17 */
          305, 689,     },
        { /* physical cpu id: 18 */
          306, 690,     },
        { /* physical cpu id: 19 */
          307, 691,     },
        { /* physical cpu id: 20 */
          308, 692,     },
        { /* physical cpu id: 21 */
          309, 693,     },
        { /* physical cpu id: 22 */
          310, 694,     },
        { /* physical cpu id: 23 */
          311, 695,     },
        { /* physical cpu id: 24 */
          312, 696,     },
        { /* physical cpu id: 25 */
          313, 697,     },
        { /* physical cpu id: 26 */
          314, 698,     },
        { /* physical cpu id: 27 */
          315, 699,     },
        { /* physical cpu id: 28 */
          316, 700,     },
        { /* physical cpu id: 29 */
          317, 701,     },
        { /* physical cpu id: 30 */
          318, 702,     },
        { /* physical cpu id: 31 */
          319, 703,     },
        { /* physical cpu id: 32 */
          320, 704,     },
        { /* physical cpu id: 33 */
          321, 705,     },
        { /* physical cpu id: 34 */
          322, 706,     },
        { /* physical cpu id: 35 */
          323, 707,     },
        { /* physical cpu id: 36 */
          324, 708,     },
        { /* physical cpu id: 37 */
          325, 709,     },
        { /* physical cpu id: 38 */
          326, 710,     },
        { /* physical cpu id: 39 */
          327, 711,     },
        { /* physical cpu id: 40 */
          328, 712,     },
        { /* physical cpu id: 41 */
          329, 713,     },
        { /* physical cpu id: 42 */
          330, 714,     },
        { /* physical cpu id: 43 */
          331, 715,     },
        { /* physical cpu id: 44 */
          332, 716,     },
        { /* physical cpu id: 45 */
          333, 717,     },
        { /* physical cpu id: 46 */
          334, 718,     },
        { /* physical cpu id: 47 */
          335, 719,     },
    },
    { 
        { /* physical cpu id: 48 */
          336, 720,     },
        { /* physical cpu id: 49 */
          337, 721,     },
        { /* physical cpu id: 50 */
          338, 722,     },
        { /* physical cpu id: 51 */
          339, 723,     },
        { /* physical cpu id: 52 */
          340, 724,     },
        { /* physical cpu id: 53 */
          341, 725,     },
        { /* physical cpu id: 54 */
          342, 726,     },
        { /* physical cpu id: 55 */
          343, 727,     },
        { /* physical cpu id: 56 */
          344, 728,     },
        { /* physical cpu id: 57 */
          345, 729,     },
        { /* physical cpu id: 58 */
          346, 730,     },
        { /* physical cpu id: 59 */
          347, 731,     },
        { /* physical cpu id: 60 */
          348, 732,     },
        { /* physical cpu id: 61 */
          349, 733,     },
        { /* physical cpu id: 62 */
          350, 734,     },
        { /* physical cpu id: 63 */
          351, 735,     },
        { /* physical cpu id: 64 */
          352, 736,     },
        { /* physical cpu id: 65 */
          353, 737,     },
        { /* physical cpu id: 66 */
          354, 738,     },
        { /* physical cpu id: 67 */
          355, 739,     },
        { /* physical cpu id: 68 */
          356, 740,     },
        { /* physical cpu id: 69 */
          357, 741,     },
        { /* physical cpu id: 70 */
          358, 742,     },
        { /* physical cpu id: 71 */
          359, 743,     },
        { /* physical cpu id: 72 */
          360, 744,     },
        { /* physical cpu id: 73 */
          361, 745,     },
        { /* physical cpu id: 74 */
          362, 746,     },
        { /* physical cpu id: 75 */
          363, 747,     },
        { /* physical cpu id: 76 */
          364, 748,     },
        { /* physical cpu id: 77 */
          365, 749,     },
        { /* physical cpu id: 78 */
          366, 750,     },
        { /* physical cpu id: 79 */
          367, 751,     },
        { /* physical cpu id: 80 */
          368, 752,     },
        { /* physical cpu id: 81 */
          369, 753,     },
        { /* physical cpu id: 82 */
          370, 754,     },
        { /* physical cpu id: 83 */
          371, 755,     },
        { /* physical cpu id: 84 */
          372, 756,     },
        { /* physical cpu id: 85 */
          373, 757,     },
        { /* physical cpu id: 86 */
          374, 758,     },
        { /* physical cpu id: 87 */
          375, 759,     },
        { /* physical cpu id: 88 */
          376, 760,     },
        { /* physical cpu id: 89 */
          377, 761,     },
        { /* physical cpu id: 90 */
          378, 762,     },
        { /* physical cpu id: 91 */
          379, 763,     },
        { /* physical cpu id: 92 */
          380, 764,     },
        { /* physical cpu id: 93 */
          381, 765,     },
        { /* physical cpu id: 94 */
          382, 766,     },
        { /* physical cpu id: 95 */
          383, 767,     },
    },
};

#endif // NUMA_CONFIG_H